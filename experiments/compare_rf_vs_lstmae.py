"""
Random Forest vs LSTM-AE 对比实验（改进版）
测试集: CICIDS2017 DDoS + Bot(APT代理)
每个攻击类型单独优化阈值 + 联合评估
"""
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import json, csv, time, warnings
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (accuracy_score, precision_score, recall_score,
                              f1_score, roc_auc_score)
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import train_test_split
warnings.filterwarnings("ignore")

BASE = r"D:\Claude  deepseek"
OUT_JSON = BASE + r"\rf_vs_lstmae_results.json"
OUT_CSV = BASE + r"\rf_vs_lstmae_metrics.csv"

BATCH_SIZE = 2048
HIDDEN_DIM = 64
LSTM_LAYERS = 1
BOTTLENECK = 32
EPOCHS = 40
LR = 1e-3

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# ========== 1. Load & Clean Data ==========
print("1. Loading data...")
mon = pd.read_csv(BASE + r"\MachineLearningCVE\Monday-WorkingHours.pcap_ISCX.csv")
mon = mon[mon[" Label"] == "BENIGN"]

ddos = pd.read_csv(BASE + r"\MachineLearningCVE\Friday-WorkingHours-Afternoon-DDos.pcap_ISCX.csv")
ddos_b = ddos[ddos[" Label"] == "BENIGN"]
ddos_a = ddos[ddos[" Label"] == "DDoS"]

bot = pd.read_csv(BASE + r"\MachineLearningCVE\Friday-WorkingHours-Morning.pcap_ISCX.csv")
bot_b = bot[bot[" Label"] == "BENIGN"]
bot_a = bot[bot[" Label"] == "Bot"]

drop_cols = [" Label"]
feature_cols = [c for c in mon.columns if c not in drop_cols]

def clean_features(df):
    X = df[feature_cols].copy()
    X = X.replace([np.inf, -np.inf], np.nan).fillna(0)
    for c in X.columns:
        q99, q01 = X[c].quantile(0.99), X[c].quantile(0.01)
        X[c] = X[c].clip(q01, q99)
    return X.values.astype(np.float32)

X_train = clean_features(mon)
X_ddos_b = clean_features(ddos_b); X_ddos_a = clean_features(ddos_a)
X_bot_b = clean_features(bot_b); X_bot_a = clean_features(bot_a)

scaler = StandardScaler().fit(X_train)
X_train_s = scaler.transform(X_train)
X_ddos_b_s = scaler.transform(X_ddos_b); X_ddos_a_s = scaler.transform(X_ddos_a)
X_bot_b_s = scaler.transform(X_bot_b); X_bot_a_s = scaler.transform(X_bot_a)

n_features = X_train.shape[1]
print(f"  Features: {n_features}, Train BENIGN: {len(X_train_s)}")

# ========== 2. LSTM-AE ==========
print("2. Training LSTM-AE...")
class LSTMAE(nn.Module):
    def __init__(self, nf, h, b, nl):
        super().__init__()
        self.enc = nn.LSTM(nf, h, nl, batch_first=True)
        self.bn = nn.Linear(h, b)
        self.de = nn.Linear(b, h)
        self.dec = nn.LSTM(h, nf, nl, batch_first=True)
    def forward(self, x):
        o, _ = self.enc(x)
        o = torch.relu(self.bn(o))
        o = torch.relu(self.de(o))
        o, _ = self.dec(o)
        return o

model = LSTMAE(n_features, HIDDEN_DIM, BOTTLENECK, LSTM_LAYERS).to(device)
opt = torch.optim.Adam(model.parameters(), lr=LR)
crit = nn.MSELoss()
X_t = torch.tensor(X_train_s).unsqueeze(1).to(device)

model.train()
for ep in range(EPOCHS):
    loss_sum = 0; n = 0
    for i in range(0, len(X_t), BATCH_SIZE):
        b = X_t[i:i+BATCH_SIZE]
        r = model(b)
        l = crit(r, b)
        opt.zero_grad(); l.backward(); opt.step()
        loss_sum += l.item(); n += 1
    if (ep+1) % 10 == 0:
        print(f"  Epoch {ep+1}/{EPOCHS} loss={loss_sum/n:.6f}")

model.eval()

def recon_errors(X):
    # Return per-sample reconstruction MSE
    errs = []
    with torch.no_grad():
        for i in range(0, len(X), BATCH_SIZE):
            batch = torch.tensor(X[i:i+BATCH_SIZE]).unsqueeze(1).to(device)
            r = model(batch)
            e = ((r - batch) ** 2).mean(dim=(1,2)).cpu().numpy()
            errs.append(e)
    return np.concatenate(errs)

# ========== 3. Threshold Optimization ==========
print("3. Optimizing thresholds...")

def find_threshold(benign_err, attack_err):
    errs = np.concatenate([benign_err, attack_err])
    labs = np.concatenate([np.zeros(len(benign_err)), np.ones(len(attack_err))])
    best_t, best_y = 0, -1
    for t in np.percentile(errs, np.linspace(50, 99.5, 300)):
        p = (errs > t).astype(int)
        tpr = recall_score(labs, p)
        fpr = np.sum((p==1)&(labs==0)) / max(np.sum(labs==0), 1)
        y = tpr - fpr
        if y > best_y: best_y = y; best_t = float(t)
    return best_t, best_y

# Use subset for threshold search to save time
n_val = 30000
ddos_be = recon_errors(X_ddos_b_s[:n_val])
ddos_ae = recon_errors(X_ddos_a_s[:n_val])
bot_be = recon_errors(X_bot_b_s[:n_val])
bot_ae = recon_errors(X_bot_a_s[:n_val])

thresh_ddos, youden_ddos = find_threshold(ddos_be, ddos_ae)
thresh_bot, youden_bot = find_threshold(bot_be, bot_ae)
# Combined: use both
all_be = np.concatenate([ddos_be, bot_be])
all_ae = np.concatenate([ddos_ae, bot_ae])
thresh_all, youden_all = find_threshold(all_be, all_ae)

print(f"  DDoS threshold={thresh_ddos:.4f} (Youden={youden_ddos:.3f})")
print(f"  Bot  threshold={thresh_bot:.4f} (Youden={youden_bot:.3f})")
print(f"  All  threshold={thresh_all:.4f} (Youden={youden_all:.3f})")

# Full recon errors for evaluation
ddos_be_full = recon_errors(X_ddos_b_s)
ddos_ae_full = recon_errors(X_ddos_a_s)
bot_be_full = recon_errors(X_bot_b_s)
bot_ae_full = recon_errors(X_bot_a_s)

# ========== 4. Random Forest ==========
print("4. Training Random Forest...")
ddos_attack_train, ddos_attack_test = train_test_split(X_ddos_a_s, test_size=0.7, random_state=42)
bot_attack_train, bot_attack_test = train_test_split(X_bot_a_s, test_size=0.7, random_state=42)

n_rf = min(50000, len(X_train_s))
X_rf_tr = np.concatenate([X_train_s[:n_rf], ddos_attack_train, bot_attack_train])
y_rf_tr = np.concatenate([np.zeros(n_rf), np.ones(len(ddos_attack_train)), np.ones(len(bot_attack_train))])
print(f"  RF train: {len(X_rf_tr)} ({np.sum(y_rf_tr==0)}BENIGN + {np.sum(y_rf_tr==1)}Attack)")

rf = RandomForestClassifier(n_estimators=100, max_depth=15, n_jobs=-1, random_state=42)
rf.fit(X_rf_tr, y_rf_tr)

# ========== 5. Evaluate ==========
print("5. Evaluating...")

def metrics(y_true, y_pred, y_score):
    return {
        "accuracy": accuracy_score(y_true, y_pred),
        "precision": precision_score(y_true, y_pred, zero_division=0),
        "recall": recall_score(y_true, y_pred, zero_division=0),
        "f1": f1_score(y_true, y_pred, zero_division=0),
        "auc": roc_auc_score(y_true, y_score),
    }

def eval_lstmae(benign_err, attack_err, threshold):
    y_true = np.concatenate([np.zeros(len(benign_err)), np.ones(len(attack_err))])
    y_score = np.concatenate([benign_err, attack_err])
    y_pred = (y_score > threshold).astype(int)
    m = metrics(y_true, y_pred, y_score)
    m.update({"tn": int(np.sum((y_pred==0)&(y_true==0))),
              "fp": int(np.sum((y_pred==1)&(y_true==0))),
              "fn": int(np.sum((y_pred==0)&(y_true==1))),
              "tp": int(np.sum((y_pred==1)&(y_true==1))),
              "threshold": threshold, "model": "LSTM-AE"})
    return m

def eval_rf(X_benign, X_attack):
    X = np.concatenate([X_benign, X_attack])
    y_true = np.concatenate([np.zeros(len(X_benign)), np.ones(len(X_attack))])
    y_pred = rf.predict(X)
    y_score = rf.predict_proba(X)[:, 1]
    m = metrics(y_true, y_pred, y_score)
    m.update({"tn": int(np.sum((y_pred==0)&(y_true==0))),
              "fp": int(np.sum((y_pred==1)&(y_true==0))),
              "fn": int(np.sum((y_pred==0)&(y_true==1))),
              "tp": int(np.sum((y_pred==1)&(y_true==1))),
              "threshold": "N/A", "model": "Random Forest"})
    return m

results = [
    {"scene": "DDoS", **eval_lstmae(ddos_be_full, ddos_ae_full, thresh_ddos)},
    {"scene": "DDoS", **eval_rf(X_ddos_b_s, ddos_attack_test)},
    {"scene": "Bot(APT)", **eval_lstmae(bot_be_full, bot_ae_full, thresh_bot)},
    {"scene": "Bot(APT)", **eval_rf(X_bot_b_s, bot_attack_test)},
    {"scene": "DDoS+Bot", **eval_lstmae(
        np.concatenate([ddos_be_full, bot_be_full]),
        np.concatenate([ddos_ae_full, bot_ae_full]), thresh_all)},
    {"scene": "DDoS+Bot", **eval_rf(
        np.concatenate([X_ddos_b_s, X_bot_b_s]),
        np.concatenate([ddos_attack_test, bot_attack_test]))},
]

# ========== 6. Print & Save ==========
print("\n" + "=" * 95)
print("Random Forest vs LSTM-AE — CICIDS2017 DDoS + Bot(APT代理) 检测对比")
print("=" * 95)
print(f"{'场景':<14} {'模型':<14} {'AUC':<8} {'F1':<8} {'Recall':<8} {'Precision':<8} {'Acc':<8} {'TP':<8} {'FP':<8}")
print("-" * 95)
for r in results:
    print(f"{r['scene']:<14} {r['model']:<14} {r['auc']:.4f}  {r['f1']:.4f}  {r['recall']:.4f}  {r['precision']:.4f}  {r['accuracy']:.4f}  {r['tp']:<8} {r['fp']:<8}")

# Sub-table for paper
print(f"\n{'=' * 70}")
print("论文用表格")
print(f"{'=' * 70}")
print(f"{'攻击类型':<14} {'模型':<14} {'AUC':<8} {'F1':<8} {'Recall':<8}")
print("-" * 48)
for r in results:
    print(f"{r['scene']:<14} {r['model']:<14} {r['auc']:.4f}  {r['f1']:.4f}  {r['recall']:.4f}")

# LaTeX table
print("\n% LaTeX Table:")
print(r"\begin{table}[h]")
print(r"\caption{Random Forest与LSTM-AE在公开数据集DDoS及Bot(APT代理)检测对比}")
print(r"\label{tab:rf-vs-lstmae}")
print(r"\begin{tabular}{lcccccc}")
print(r"\hline")
print(r"攻击类型 & 模型 & AUC & F1 & Recall & Precision & Accuracy \\")
print(r"\hline")
for r in results:
    print(f"{r['scene']} & {r['model']} & {r['auc']:.3f} & {r['f1']:.3f} & {r['recall']:.3f} & {r['precision']:.3f} & {r['accuracy']:.3f} \\\\")
print(r"\hline")
print(r"\end{tabular}")
print(r"\end{table}")

# Save
summary = {
    "experiment": "Random Forest vs LSTM-AE on CICIDS2017 DDoS + Bot(APT proxy)",
    "config": {"lstm_hidden": HIDDEN_DIM, "lstm_layers": LSTM_LAYERS, "bottleneck": BOTTLENECK,
               "epochs": EPOCHS, "rf_estimators": 100, "rf_max_depth": 15,
               "train": "Monday BENIGN (529,918 flows)",
               "ddos_test": "Friday DDoS (97,718B + 128,027DDoS)",
               "bot_test": "Friday Bot as APT proxy (189,067B + 1,966Bot)",
               "note": "LSTM-AE: unsupervised (only BENIGN training); RF: supervised (BENIGN + 30% attack samples)"},
    "results": results,
}
with open(OUT_JSON, "w", encoding="utf-8") as f:
    json.dump(summary, f, ensure_ascii=False, indent=2)

with open(OUT_CSV, "w", newline="", encoding="utf-8-sig") as f:
    w = csv.writer(f)
    w.writerow(["攻击类型", "模型", "AUC", "F1", "Recall", "Precision", "Accuracy", "TP", "FP", "TN", "FN", "阈值"])
    for r in results:
        w.writerow([r["scene"], r["model"], f"{r['auc']:.4f}", f"{r['f1']:.4f}",
                    f"{r['recall']:.4f}", f"{r['precision']:.4f}", f"{r['accuracy']:.4f}",
                    r["tp"], r["fp"], r["tn"], r["fn"], r.get("threshold","N/A")])

print(f"\nJSON: {OUT_JSON}")
print(f"CSV:  {OUT_CSV}")
print("Done!")
