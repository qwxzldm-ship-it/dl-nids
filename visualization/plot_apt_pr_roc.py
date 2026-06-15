"""APT检测 PR+ROC曲线图"""
import warnings, json
from pathlib import Path
import numpy as np
import torch
import torch.nn as nn
from sklearn.metrics import precision_recall_curve, roc_curve, auc
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

warnings.filterwarnings("ignore")

BASE = Path(r"D:\Claude  deepseek")
DATA_DIR = BASE / "实验生成数据"
OUT_DIR = BASE / "对付指导老师用" / "figures"
OUT_DIR.mkdir(parents=True, exist_ok=True)
DEVICE = "cpu"
SEED = 42
EPOCHS = 200
LR = 1e-3

plt.rcParams['font.family'] = 'SimHei'
plt.rcParams['axes.unicode_minus'] = False

torch.manual_seed(SEED)
np.random.seed(SEED)


def load_csv(path):
    import pandas as pd
    df = pd.read_csv(path)
    return np.nan_to_num(df.values.astype(np.float32), nan=0.0, posinf=0.0, neginf=0.0)


class AE(nn.Module):
    def __init__(self, dim, hidden=64):
        super().__init__()
        self.encoder = nn.Sequential(nn.Linear(dim, hidden), nn.ReLU())
        self.decoder = nn.Sequential(nn.Linear(hidden, dim))

    def forward(self, x):
        return self.decoder(self.encoder(x))


class LSTMAE(nn.Module):
    def __init__(self, dim, hidden=256, layers=1):
        super().__init__()
        self.lstm_enc = nn.LSTM(dim, hidden, layers, batch_first=True)
        self.lstm_dec = nn.LSTM(hidden, hidden, layers, batch_first=True)
        self.fc_out = nn.Linear(hidden, dim)

    def forward(self, x):
        if x.dim() == 2:
            x = x.unsqueeze(1)
        _, (h_n, _) = self.lstm_enc(x)
        h_rep = h_n[-1].unsqueeze(1).repeat(1, x.size(1), 1)
        out, _ = self.lstm_dec(h_rep)
        return self.fc_out(out).squeeze(1)


def train_model(model, X, epochs, lr):
    model.train()
    model.to(DEVICE)
    opt = torch.optim.Adam(model.parameters(), lr=lr)
    sch = torch.optim.lr_scheduler.CosineAnnealingLR(opt, epochs)
    loss_fn = nn.MSELoss()
    Xt = torch.tensor(X, dtype=torch.float32, device=DEVICE)
    loader = torch.utils.data.DataLoader(
        torch.utils.data.TensorDataset(Xt), batch_size=64, shuffle=True)
    for _ in range(epochs):
        for (batch,) in loader:
            opt.zero_grad()
            loss = loss_fn(model(batch), batch)
            loss.backward()
            opt.step()
        sch.step()
    model.eval()


@torch.no_grad()
def recon_scores(model, X):
    model.eval()
    model.to(DEVICE)
    Xt = torch.tensor(X, dtype=torch.float32, device=DEVICE)
    scores = []
    for i in range(0, len(Xt), 256):
        batch = Xt[i:i + 256]
        recon = model(batch)
        scores.append(torch.mean((recon - batch) ** 2, dim=1).cpu().numpy())
    return np.concatenate(scores)


def main():
    print("[1] 加载数据...")
    X_normal = load_csv(DATA_DIR / "normal_flows.csv")
    X_apt = load_csv(DATA_DIR / "apt_flows.csv")
    input_dim = X_normal.shape[1]

    n_train = int(len(X_normal) * 0.8)
    idx = np.random.permutation(len(X_normal))
    X_train_raw = X_normal[idx[:n_train]]
    X_test_norm = X_normal[idx[n_train:]]

    mean = X_train_raw.mean(axis=0, keepdims=True)
    std = X_train_raw.std(axis=0, keepdims=True)
    std[std == 0] = 1.0
    X_train = (X_train_raw - mean) / std

    X_test_all = np.concatenate([X_test_norm, X_apt], axis=0)
    X_test_pp = (X_test_all - mean) / std
    y_test = np.concatenate([np.zeros(len(X_test_norm)), np.ones(len(X_apt))])

    print(f"  训练: {len(X_train)}, 测试正常: {len(X_test_norm)}, APT: {len(X_apt)}")

    # 训练 AE
    print("[2] 训练 AE...")
    ae = AE(input_dim, hidden=64)
    train_model(ae, X_train, EPOCHS, LR)
    scores_ae = recon_scores(ae, X_test_pp)

    # 训练 LSTM-AE
    print("[3] 训练 LSTM-AE (hidden=256)...")
    lstmae = LSTMAE(input_dim, hidden=256, layers=1)
    train_model(lstmae, X_train, EPOCHS, LR)
    scores_lstm = recon_scores(lstmae, X_test_pp)

    # ==================== 画图 ====================
    print("[4] 绘制 PR+ROC 合并图...")
    fig, (ax_pr, ax_roc) = plt.subplots(1, 2, figsize=(13, 5.5))

    colors = {'AE': '#C0392B', 'LSTM-AE': '#2471A3'}
    scores_dict = {'AE': scores_ae, 'LSTM-AE': scores_lstm}
    auc_dict = {}

    for name, scores in scores_dict.items():
        # PR
        precision, recall, _ = precision_recall_curve(y_test, scores)
        ax_pr.plot(recall, precision, color=colors[name], linewidth=2.2,
                   label=f'{name} (AP={auc(recall, precision):.4f})')

        # ROC
        fpr, tpr, _ = roc_curve(y_test, scores)
        roc_auc = auc(fpr, tpr)
        auc_dict[name] = roc_auc
        ax_roc.plot(fpr, tpr, color=colors[name], linewidth=2.2,
                    label=f'{name} (AUC={roc_auc:.4f})')

    # PR 子图
    ax_pr.set_xlabel('Recall', fontsize=12)
    ax_pr.set_ylabel('Precision', fontsize=12)
    ax_pr.set_title('APT Detection — PR Curve', fontsize=13, fontweight='bold')
    ax_pr.set_xlim(0, 1.02)
    ax_pr.set_ylim(0, 1.02)
    ax_pr.grid(True, alpha=0.3)
    ax_pr.legend(fontsize=11, loc='lower left')

    # ROC 子图
    ax_roc.set_xlabel('False Positive Rate', fontsize=12)
    ax_roc.set_ylabel('True Positive Rate', fontsize=12)
    ax_roc.set_title('APT Detection — ROC Curve', fontsize=13, fontweight='bold')
    ax_roc.set_xlim(0, 1.02)
    ax_roc.set_ylim(0, 1.02)
    ax_roc.plot([0, 1], [0, 1], 'k--', linewidth=0.8, alpha=0.3, label='Random')
    ax_roc.grid(True, alpha=0.3)
    ax_roc.legend(fontsize=11, loc='lower right')

    fig.suptitle('APT Attack Detection: PR & ROC Curves', fontsize=14, fontweight='bold', y=1.01)
    fig.tight_layout()
    out_path = OUT_DIR / 'pr_roc_apt.png'
    fig.savefig(out_path, dpi=150, bbox_inches='tight')
    plt.close()
    print(f"  → {out_path}")

    # 保存曲线数据
    data_out = {}
    for name, scores in scores_dict.items():
        precision, recall, _ = precision_recall_curve(y_test, scores)
        fpr, tpr, _ = roc_curve(y_test, scores)
        data_out[name] = {
            'AUC': round(auc(fpr, tpr), 4),
            'AP': round(auc(recall, precision), 4),
            'PR_points': len(precision),
            'ROC_points': len(fpr),
        }
    print(f"\n  AE:  AUC={data_out['AE']['AUC']}, AP={data_out['AE']['AP']}")
    print(f"  LSTM-AE: AUC={data_out['LSTM-AE']['AUC']}, AP={data_out['LSTM-AE']['AP']}")
    print("\nDone.")


if __name__ == '__main__':
    main()
