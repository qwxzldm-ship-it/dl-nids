"""
新攻击检测实验: AE vs LSTM-AE 检测 DDoS + APT
训练: 正常流量
测试: DDoS攻击 + APT模拟
"""
import warnings
from pathlib import Path
import numpy as np
import torch
import torch.nn as nn
from sklearn.metrics import (accuracy_score, precision_score, recall_score,
                              f1_score, roc_auc_score, confusion_matrix)

warnings.filterwarnings("ignore")

BASE = Path(r"D:\Claude  deepseek")
DATA_DIR = BASE / "实验生成数据"
DEVICE = "cpu"
SEED = 42
EPOCHS = 200
LR = 1e-3
DDoS_SAMPLE = 5000

torch.manual_seed(SEED)
np.random.seed(SEED)


def load_flow_csv(filepath):
    """加载pcap_to_flows.py生成的CSV"""
    import pandas as pd
    df = pd.read_csv(filepath)
    return df.values.astype(np.float32)


def preprocess(X_train, X_test):
    """标准化: fit on train, apply to all"""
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
        self.lstm_enc = nn.LSTM(input_dim, hidden_dim, num_layers,
                                batch_first=True, dropout=0.0)
        self.lstm_dec = nn.LSTM(hidden_dim, hidden_dim, num_layers,
                                batch_first=True, dropout=0.0)
        self.fc_out = nn.Linear(hidden_dim, input_dim)

    def forward(self, x):
        if x.dim() == 2:
            x = x.unsqueeze(1)
        _, (h_n, _) = self.lstm_enc(x)
        h_rep = h_n[-1].unsqueeze(1).repeat(1, x.size(1), 1)
        out, _ = self.lstm_dec(h_rep)
        return self.fc_out(out).squeeze(1)

    def count_params(self):
        return sum(p.numel() for p in self.parameters() if p.requires_grad)


# ==================== 训练 & 评估 ====================
@torch.no_grad()
def compute_scores(model, X):
    model.eval()
    model.to(DEVICE)
    X_tensor = torch.tensor(X, dtype=torch.float32, device=DEVICE)
    scores = []
    for i in range(0, len(X_tensor), 256):
        batch = X_tensor[i:i + 256]
        recon = model(batch)
        scores.append(torch.mean((recon - batch) ** 2, dim=1).cpu().numpy())
    return np.concatenate(scores)


def train_ae(model, X_train, epochs, lr):
    model.train()
    model.to(DEVICE)
    optimizer = torch.optim.Adam(model.parameters(), lr=lr)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, epochs)
    loss_fn = nn.MSELoss()
    Xt = torch.tensor(X_train, dtype=torch.float32, device=DEVICE)
    loader = torch.utils.data.DataLoader(
        torch.utils.data.TensorDataset(Xt), batch_size=64, shuffle=True)
    for _ in range(epochs):
        for (batch,) in loader:
            optimizer.zero_grad()
            loss = loss_fn(model(batch), batch)
            loss.backward()
            optimizer.step()
        scheduler.step()
    model.eval()
    with torch.no_grad():
        final = loss_fn(model(Xt), Xt).item()
    return final


def evaluate(model, X_train_pp, X_test_pp, y_test):
    train_scores = compute_scores(model, X_train_pp)
    test_scores = compute_scores(model, X_test_pp)
    auc_val = roc_auc_score(y_test, test_scores)

    best_f1, best = 0, {}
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
            "TP": int(tp), "TN": int(tn), "FP": int(fp), "FN": int(fn),
            "Threshold": float(thr),
        }
        if m["F1"] > best_f1:
            best_f1 = m["F1"]
            best = m
    best["AUC"] = auc_val
    return best, test_scores


# ==================== 主流程 ====================
def main():
    print("=" * 60)
    print("DDoS & APT 检测实验")
    print("=" * 60)

    # 1. 加载数据
    print("\n[1] 加载数据...")
    X_normal = load_flow_csv(DATA_DIR / "normal_flows.csv")
    X_ddos_all = load_flow_csv(DATA_DIR / "ddos_flows.csv")
    X_apt = load_flow_csv(DATA_DIR / "apt_flows.csv")

    # 处理NaN/Inf
    X_normal = np.nan_to_num(X_normal, nan=0.0, posinf=0.0, neginf=0.0)
    X_ddos_all = np.nan_to_num(X_ddos_all, nan=0.0, posinf=0.0, neginf=0.0)
    X_apt = np.nan_to_num(X_apt, nan=0.0, posinf=0.0, neginf=0.0)

    input_dim = X_normal.shape[1]
    print(f"  Normal: {len(X_normal)}, DDoS: {len(X_ddos_all)}(采样{DDoS_SAMPLE}), APT: {len(X_apt)}, dim={input_dim}")

    # DDoS采样
    if len(X_ddos_all) > DDoS_SAMPLE:
        rng = np.random.RandomState(SEED)
        idx = rng.choice(len(X_ddos_all), DDoS_SAMPLE, replace=False)
        X_ddos = X_ddos_all[idx]
    else:
        X_ddos = X_ddos_all

    # 2. 划分训练/测试
    print("\n[2] 划分训练集...")
    n_train = int(len(X_normal) * 0.8)
    idx = np.random.permutation(len(X_normal))
    X_train_raw = X_normal[idx[:n_train]]
    X_test_norm = X_normal[idx[n_train:]]

    # 标准化
    X_train, _ = preprocess(X_train_raw, X_train_raw)

    print(f"  训练集: {len(X_train)} 条正常流量")

    # 3. 训练 AE
    print("\n[3] 训练 AE...")
    ae = AE(input_dim, hidden=64)
    loss_ae = train_ae(ae, X_train, EPOCHS, LR)
    print(f"  Final loss: {loss_ae:.6f}, Params: {ae.count_params():,}")

    # 4. 训练 LSTM-AE
    print("\n[4] 训练 LSTM-AE (hidden=256)...")
    lstmae = LSTMAE(input_dim, hidden_dim=256, num_layers=1)
    loss_lstm = train_ae(lstmae, X_train, EPOCHS, LR)
    print(f"  Final loss: {loss_lstm:.6f}, Params: {lstmae.count_params():,}")

    # 5. 评估
    print("\n[5] 评估...")
    scenarios = [
        ("DDoS", X_ddos),
        ("APT", X_apt),
    ]

    results = []
    for name, X_attack in scenarios:
        X_test = np.concatenate([X_test_norm, X_attack], axis=0)
        y_test = np.concatenate([np.zeros(len(X_test_norm)), np.ones(len(X_attack))])
        _, X_test_pp = preprocess(X_train_raw, X_test)

        ae_m, _ = evaluate(ae, X_train, X_test_pp, y_test)
        lstm_m, _ = evaluate(lstmae, X_train, X_test_pp, y_test)

        print(f"\n  === {name} (正常{len(X_test_norm)} + 攻击{len(X_attack)}) ===")
        print(f"  AE:       Acc={ae_m['Accuracy']:.4f} Prec={ae_m['Precision']:.4f} Rec={ae_m['Recall']:.4f} F1={ae_m['F1']:.4f} AUC={ae_m['AUC']:.4f} FPR={ae_m['FPR']:.4f}")
        print(f"  LSTM-AE:  Acc={lstm_m['Accuracy']:.4f} Prec={lstm_m['Precision']:.4f} Rec={lstm_m['Recall']:.4f} F1={lstm_m['F1']:.4f} AUC={lstm_m['AUC']:.4f} FPR={lstm_m['FPR']:.4f}")

        results.append((name, ae_m, lstm_m))

    # 6. 汇总表格
    print("\n" + "=" * 80)
    print("  检测效果汇总")
    print("=" * 80)
    print(f"{'场景':<10} {'模型':<10} {'Acc':<8} {'Prec':<8} {'Recall':<8} {'F1':<8} {'AUC':<8} {'FPR':<8} {'参数量':<10}")
    print("-" * 80)
    for name, ae_m, lstm_m in results:
        print(f"{name:<10} {'AE':<10} {ae_m['Accuracy']:<8.4f} {ae_m['Precision']:<8.4f} {ae_m['Recall']:<8.4f} {ae_m['F1']:<8.4f} {ae_m['AUC']:<8.4f} {ae_m['FPR']:<8.4f} {ae.count_params():<10,}")
        print(f"{'':10} {'LSTM-AE':<10} {lstm_m['Accuracy']:<8.4f} {lstm_m['Precision']:<8.4f} {lstm_m['Recall']:<8.4f} {lstm_m['F1']:<8.4f} {lstm_m['AUC']:<8.4f} {lstm_m['FPR']:<8.4f} {lstmae.count_params():<10,}")

    print("\nDone.")


if __name__ == "__main__":
    main()
