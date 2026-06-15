"""AE vs LSTM-AE 检测效果对比表"""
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
FEATURE_LIST_FILE = BASE / "feature_list.json"
DEVICE = "cpu"
SEED = 42
EPOCHS = 200
LR = 1e-3

torch.manual_seed(SEED)
np.random.seed(SEED)

SKIP_COLS = {"Flow ID", "Src IP", "Src Port", "Dst IP", "Dst Port", "Timestamp"}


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


# ==================== AE 模型 ====================
class AE(nn.Module):
    def __init__(self, input_dim, hidden=64):
        super().__init__()
        self.encoder = nn.Sequential(
            nn.Linear(input_dim, hidden),
            nn.ReLU(),
        )
        self.decoder = nn.Sequential(
            nn.Linear(hidden, input_dim),
        )

    def forward(self, x):
        return self.decoder(self.encoder(x))

    def count_params(self):
        return sum(p.numel() for p in self.parameters() if p.requires_grad)


# ==================== LSTM-AE ====================
class LSTMAE(nn.Module):
    def __init__(self, input_dim, hidden_dim=256, num_layers=1):
        super().__init__()
        lstm_dropout = 0.0
        self.lstm_enc = nn.LSTM(input_dim, hidden_dim, num_layers,
                                batch_first=True, dropout=lstm_dropout)
        self.lstm_dec = nn.LSTM(hidden_dim, hidden_dim, num_layers,
                                batch_first=True, dropout=lstm_dropout)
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
    all_scores = []
    bs = 256
    for i in range(0, len(X_tensor), bs):
        batch = X_tensor[i:i + bs]
        recon = model(batch)
        scores = torch.mean((recon - batch) ** 2, dim=1)
        all_scores.append(scores.cpu().numpy())
    return np.concatenate(all_scores)


def train_ae(model, X_train, epochs, lr):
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
    final_loss = epoch_loss / len(X_train)
    return final_loss


def evaluate(model, X_train_pp, X_test_pp, y_test):
    train_scores = compute_recon_errors(model, X_train_pp)
    test_scores = compute_recon_errors(model, X_test_pp)
    auc_val = roc_auc_score(y_test, test_scores)
    best_f1, best_metrics = 0, {}
    for pct in [90, 95, 96, 97, 98, 99, 99.5, 99.9]:
        thr = np.percentile(train_scores, pct)
        pred = (test_scores > thr).astype(int)
        cm = confusion_matrix(y_test, pred)
        tn, fp, fn, tp = cm.ravel()
        metrics = {
            "Accuracy": accuracy_score(y_test, pred),
            "Precision": precision_score(y_test, pred, zero_division=0),
            "Recall": recall_score(y_test, pred, zero_division=0),
            "F1": f1_score(y_test, pred, zero_division=0),
            "FPR": fp / (fp + tn) if (fp + tn) > 0 else 0,
            "TP": tp, "TN": tn, "FP": fp, "FN": fn,
        }
        if metrics["F1"] > best_f1:
            best_f1 = metrics["F1"]
            best_metrics = metrics
    best_metrics["AUC"] = auc_val
    return best_metrics


def main():
    print("加载数据...")
    X_normal = load_csv_data(DATA_DIR / "normal.csv")
    X_scan = load_csv_data(DATA_DIR / "scan.csv")
    X_ssh = load_csv_data(DATA_DIR / "ssh_bruteforce.csv")
    input_dim = X_normal.shape[1]
    print(f"  normal={len(X_normal)}, scan={len(X_scan)}, ssh={len(X_ssh)}, dim={input_dim}")

    # 划分
    n_train = int(len(X_normal) * 0.8)
    idx = np.random.permutation(len(X_normal))
    X_train = X_normal[idx[:n_train]]
    X_test_normal = X_normal[idx[n_train:]]
    X_train_pp, _ = preprocess(X_train, X_train)  # just get mean/std

    # ==================== 训练 AE ====================
    print("\n训练 AE...")
    ae = AE(input_dim, hidden=64)
    final_loss = train_ae(ae, X_train_pp, EPOCHS, LR)
    print(f"  AE final loss = {final_loss:.6f}, params = {ae.count_params()}")

    # ==================== 加载 LSTM-AE ====================
    print("加载 LSTM-AE (hidden=256)...")
    lstmae = LSTMAE(input_dim, hidden_dim=256, num_layers=1)
    lstmae.load_state_dict(torch.load(MODEL_DIR / "lstmae_hidden_256.pt", map_location=DEVICE))
    print(f"  LSTM-AE params = {lstmae.count_params()}")

    # ==================== 评估 ====================
    scenarios = [
        ("Scan", X_scan),
        ("SSH Brute Force", X_ssh),
    ]

    table = []
    for name, X_attack in scenarios:
        X_test = np.concatenate([X_test_normal, X_attack], axis=0)
        y_test = np.concatenate([np.zeros(len(X_test_normal)), np.ones(len(X_attack))])
        _, X_test_pp = preprocess(X_train, X_test)

        ae_m = evaluate(ae, X_train_pp, X_test_pp, y_test)
        lstm_m = evaluate(lstmae, X_train_pp, X_test_pp, y_test)

        print(f"\n{name} (正常{len(X_test_normal)} + 攻击{len(X_attack)})")
        print(f"  AE:      Acc={ae_m['Accuracy']:.4f} Prec={ae_m['Precision']:.4f} Rec={ae_m['Recall']:.4f} F1={ae_m['F1']:.4f} AUC={ae_m['AUC']:.4f} FPR={ae_m['FPR']:.4f}")
        print(f"  LSTM-AE: Acc={lstm_m['Accuracy']:.4f} Prec={lstm_m['Precision']:.4f} Rec={lstm_m['Recall']:.4f} F1={lstm_m['F1']:.4f} AUC={lstm_m['AUC']:.4f} FPR={lstm_m['FPR']:.4f}")

        table.append((name, ae_m, lstm_m))

    # 输出表格
    print("\n" + "=" * 80)
    print("  AE vs LSTM-AE 检测效果对比")
    print("=" * 80)
    print()
    print("| 场景 | 模型 | Acc | Prec | Recall | F1 | AUC | FPR | 参数量 |")
    print("|---|---|---|---|---|---|---|---|")
    for name, ae_m, lstm_m in table:
        print(f"| {name} | AE | {ae_m['Accuracy']:.4f} | {ae_m['Precision']:.4f} | {ae_m['Recall']:.4f} | {ae_m['F1']:.4f} | {ae_m['AUC']:.4f} | {ae_m['FPR']:.4f} | {ae.count_params():,} |")
        print(f"| | LSTM-AE | {lstm_m['Accuracy']:.4f} | {lstm_m['Precision']:.4f} | {lstm_m['Recall']:.4f} | {lstm_m['F1']:.4f} | {lstm_m['AUC']:.4f} | {lstm_m['FPR']:.4f} | {lstmae.count_params():,} |")
    print()


if __name__ == "__main__":
    main()
