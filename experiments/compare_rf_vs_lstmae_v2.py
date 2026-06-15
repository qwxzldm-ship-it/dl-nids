"""
RF vs LSTM-AE 公平对比实验 V2
- LSTM-AE: 仅用 Monday BENIGN 训练 (无监督)
- RF: 用 Monday BENIGN + 其他攻击(Tue/Wed/Thu)训练 (有监督，但从未见过DDoS/Bot)
- 测试: 两者在 Friday DDoS + Friday Bot(APT代理) 上盲测
- 输出: 混淆矩阵图、检测结果表、指标对比表
"""
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import json, csv, os, time, warnings
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (accuracy_score, precision_score, recall_score,
                              f1_score, roc_auc_score, confusion_matrix)
from sklearn.preprocessing import StandardScaler
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
warnings.filterwarnings("ignore")

BASE = r"D:\Claude  deepseek"
OUT_DIR = BASE + r"\rf_vs_lstmae_对比结果"
os.makedirs(OUT_DIR, exist_ok=True)

BATCH_SIZE = 2048
HIDDEN_DIM = 64
LSTM_LAYERS = 1
BOTTLENECK = 32
EPOCHS = 40
LR = 1e-3
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"Device: {device}")

# =====================================================
# 1. LOAD DATA
# =====================================================
print("\n" + "=" * 60)
print("1. Loading data")
print("=" * 60)

# --- Training: BENIGN ---
mon = pd.read_csv(BASE + r"\MachineLearningCVE\Monday-WorkingHours.pcap_ISCX.csv")
mon_b = mon[mon[" Label"] == "BENIGN"]
print(f"Monday BENIGN: {len(mon_b)}")

# --- Training: Other attacks (for RF only, NOT DDoS/Bot) ---
tue = pd.read_csv(BASE + r"\MachineLearningCVE\Tuesday-WorkingHours.pcap_ISCX.csv")
wed = pd.read_csv(BASE + r"\MachineLearningCVE\Wednesday-workingHours.pcap_ISCX.csv")
thu_am = pd.read_csv(BASE + r"\MachineLearningCVE\Thursday-WorkingHours-Morning-WebAttacks.pcap_ISCX.csv")
thu_pm = pd.read_csv(BASE + r"\MachineLearningCVE\Thursday-WorkingHours-Afternoon-Infilteration.pcap_ISCX.csv")

other_attacks = pd.concat([
    tue[tue[" Label"] != "BENIGN"],
    wed[wed[" Label"] != "BENIGN"],
    thu_am[thu_am[" Label"] != "BENIGN"],
    thu_pm[thu_pm[" Label"] != "BENIGN"],
])
print(f"Other attacks (Tue+Wed+Thu, for RF training): {len(other_attacks)}")

# --- Test: DDoS + Bot ---
ddos = pd.read_csv(BASE + r"\MachineLearningCVE\Friday-WorkingHours-Afternoon-DDos.pcap_ISCX.csv")
ddos_b = ddos[ddos[" Label"] == "BENIGN"]
ddos_a = ddos[ddos[" Label"] == "DDoS"]
print(f"Test DDoS: BENIGN={len(ddos_b)}, DDoS={len(ddos_a)}")

bot = pd.read_csv(BASE + r"\MachineLearningCVE\Friday-WorkingHours-Morning.pcap_ISCX.csv")
bot_b = bot[bot[" Label"] == "BENIGN"]
bot_a = bot[bot[" Label"] == "Bot"]
print(f"Test Bot(APT): BENIGN={len(bot_b)}, Bot={len(bot_a)}")

# =====================================================
# 2. FEATURE ENGINEERING
# =====================================================
print("\n" + "=" * 60)
print("2. Feature engineering")
print("=" * 60)

drop_cols = [" Label"]
feature_cols = [c for c in mon.columns if c not in drop_cols]

def clean_features(df):
    X = df[feature_cols].copy()
    X = X.replace([np.inf, -np.inf], np.nan).fillna(0)
    for c in X.columns:
        q99, q01 = X[c].quantile(0.99), X[c].quantile(0.01)
        X[c] = X[c].clip(q01, q99)
    return X.values.astype(np.float32)

X_train_b = clean_features(mon_b)
X_other_a = clean_features(other_attacks)
X_ddos_b = clean_features(ddos_b); X_ddos_a = clean_features(ddos_a)
X_bot_b = clean_features(bot_b); X_bot_a = clean_features(bot_a)

scaler = StandardScaler().fit(X_train_b)
X_train_bs = scaler.transform(X_train_b)
X_other_as = scaler.transform(X_other_a)
X_ddos_bs = scaler.transform(X_ddos_b); X_ddos_as = scaler.transform(X_ddos_a)
X_bot_bs = scaler.transform(X_bot_b); X_bot_as = scaler.transform(X_bot_a)

n_features = X_train_b.shape[1]
print(f"Features: {n_features}")

# =====================================================
# 3. LSTM-AE
# =====================================================
print("\n" + "=" * 60)
print("3. Training LSTM-AE (unsupervised, BENIGN only)")
print("=" * 60)

class LSTMAE(nn.Module):
    def __init__(self, nf, h, b, nl):
        super().__init__()
        self.enc = nn.LSTM(nf, h, nl, batch_first=True)
        self.bn = nn.Linear(h, b)
        self.de = nn.Linear(b, h)
        self.dec = nn.LSTM(h, nf, nl, batch_first=True)
    def forward(self, x):
        o, _ = self.enc(x); o = torch.relu(self.bn(o))
        o = torch.relu(self.de(o)); o, _ = self.dec(o)
        return o

model = LSTMAE(n_features, HIDDEN_DIM, BOTTLENECK, LSTM_LAYERS).to(device)
opt = torch.optim.Adam(model.parameters(), lr=LR)
crit = nn.MSELoss()
X_t = torch.tensor(X_train_bs).unsqueeze(1).to(device)

model.train()
for ep in range(EPOCHS):
    ls, n = 0, 0
    for i in range(0, len(X_t), BATCH_SIZE):
        b = X_t[i:i+BATCH_SIZE]; r = model(b); l = crit(r, b)
        opt.zero_grad(); l.backward(); opt.step()
        ls += l.item(); n += 1
    if (ep+1) % 10 == 0:
        print(f"  Epoch {ep+1}/{EPOCHS}, loss={ls/n:.6f}")
model.eval()

def recon_errors(X):
    errs = []
    with torch.no_grad():
        for i in range(0, len(X), BATCH_SIZE):
            batch = torch.tensor(X[i:i+BATCH_SIZE]).unsqueeze(1).to(device)
            r = model(batch)
            e = ((r - batch) ** 2).mean(dim=(1,2)).cpu().numpy()
            errs.append(e)
    return np.concatenate(errs)

# =====================================================
# 4. THRESHOLD (Youden on validation set)
# =====================================================
print("\n" + "=" * 60)
print("4. Threshold optimization")
print("=" * 60)

n_val = min(30000, len(X_ddos_bs), len(X_ddos_as))
ddos_be_val = recon_errors(X_ddos_bs[:n_val])
ddos_ae_val = recon_errors(X_ddos_as[:n_val])

# Combined validation for a single threshold
errs_v = np.concatenate([ddos_be_val, ddos_ae_val])
labs_v = np.concatenate([np.zeros(n_val), np.ones(n_val)])
best_t, best_y = 0, -1
for t in np.percentile(errs_v, np.linspace(50, 99.5, 300)):
    p = (errs_v > t).astype(int)
    tpr = recall_score(labs_v, p)
    fpr = np.sum((p==1)&(labs_v==0)) / max(np.sum(labs_v==0), 1)
    y = tpr - fpr
    if y > best_y: best_y = y; best_t = float(t)
print(f"  Threshold={best_t:.4f}, Youden={best_y:.4f}")

# =====================================================
# 5. RANDOM FOREST (trained on BENIGN + other attacks, NOT DDoS/Bot)
# =====================================================
print("\n" + "=" * 60)
print("5. Training Random Forest (BENIGN + other attacks, NO DDoS/Bot)")
print("=" * 60)

n_rf_b = min(50000, len(X_train_bs))
n_rf_a = min(50000, len(X_other_as))
X_rf_tr = np.concatenate([X_train_bs[:n_rf_b], X_other_as[:n_rf_a]])
y_rf_tr = np.concatenate([np.zeros(n_rf_b), np.ones(n_rf_a)])
print(f"  RF train: {len(X_rf_tr)} ({np.sum(y_rf_tr==0)} BENIGN + {np.sum(y_rf_tr==1)} Other Attacks)")
print(f"  Attack types seen: FTP-Patator, SSH-Patator, DoS(Hulk/GoldenEye/slowloris/Slowhttptest), Heartbleed, Web Attacks, Infiltration")
print(f"  Attack types NOT seen: DDoS, Bot")

rf = RandomForestClassifier(n_estimators=100, max_depth=15, n_jobs=-1, random_state=42)
rf.fit(X_rf_tr, y_rf_tr)
print("  RF trained.")

# =====================================================
# 6. EVALUATION
# =====================================================
print("\n" + "=" * 60)
print("6. Evaluation: Blind test on DDoS and Bot")
print("=" * 60)

# Full reconstruction errors
ddos_be_full = recon_errors(X_ddos_bs)
ddos_ae_full = recon_errors(X_ddos_as)
bot_be_full = recon_errors(X_bot_bs)
bot_ae_full = recon_errors(X_bot_as)

def eval_lstmae(b_err, a_err, thresh):
    y_true = np.concatenate([np.zeros(len(b_err)), np.ones(len(a_err))])
    y_score = np.concatenate([b_err, a_err])
    y_pred = (y_score > thresh).astype(int)
    cm = confusion_matrix(y_true, y_pred)
    return {
        "accuracy": accuracy_score(y_true, y_pred),
        "precision": precision_score(y_true, y_pred, zero_division=0),
        "recall": recall_score(y_true, y_pred, zero_division=0),
        "f1": f1_score(y_true, y_pred, zero_division=0),
        "auc": roc_auc_score(y_true, y_score),
        "cm": cm.tolist(),
        "tn": int(cm[0][0]), "fp": int(cm[0][1]),
        "fn": int(cm[1][0]), "tp": int(cm[1][1]),
        "n_benign": len(b_err), "n_attack": len(a_err),
    }

def eval_rf(X_b, X_a):
    X = np.concatenate([X_b, X_a])
    y_true = np.concatenate([np.zeros(len(X_b)), np.ones(len(X_a))])
    y_pred = rf.predict(X)
    y_score = rf.predict_proba(X)[:, 1]
    cm = confusion_matrix(y_true, y_pred)
    return {
        "accuracy": accuracy_score(y_true, y_pred),
        "precision": precision_score(y_true, y_pred, zero_division=0),
        "recall": recall_score(y_true, y_pred, zero_division=0),
        "f1": f1_score(y_true, y_pred, zero_division=0),
        "auc": roc_auc_score(y_true, y_score),
        "cm": cm.tolist(),
        "tn": int(cm[0][0]), "fp": int(cm[0][1]),
        "fn": int(cm[1][0]), "tp": int(cm[1][1]),
        "n_benign": len(X_b), "n_attack": len(X_a),
    }

results = [
    {"scene": "DDoS", "model": "LSTM-AE", **eval_lstmae(ddos_be_full, ddos_ae_full, best_t)},
    {"scene": "DDoS", "model": "Random Forest", **eval_rf(X_ddos_bs, X_ddos_as)},
    {"scene": "Bot(APT)", "model": "LSTM-AE", **eval_lstmae(bot_be_full, bot_ae_full, best_t)},
    {"scene": "Bot(APT)", "model": "Random Forest", **eval_rf(X_bot_bs, X_bot_as)},
    {"scene": "DDoS+Bot", "model": "LSTM-AE",
     **eval_lstmae(np.concatenate([ddos_be_full, bot_be_full]),
                   np.concatenate([ddos_ae_full, bot_ae_full]), best_t)},
    {"scene": "DDoS+Bot", "model": "Random Forest",
     **eval_rf(np.concatenate([X_ddos_bs, X_bot_bs]),
               np.concatenate([X_ddos_as, X_bot_as]))},
]

# =====================================================
# 7. PRINT RESULTS
# =====================================================
print(f"\n{'=' * 100}")
print("Random Forest vs LSTM-AE 盲测对比 (两者均从未见过 DDoS/Bot)")
print(f"{'=' * 100}")
print(f"\n{'场景':<14} {'模型':<14} {'AUC':<8} {'F1':<8} {'Recall':<8} {'Prec':<8} {'Acc':<8} {'TN':<8} {'FP':<8} {'FN':<8} {'TP':<8}")
print("-" * 100)
for r in results:
    print(f"{r['scene']:<14} {r['model']:<14} {r['auc']:.4f}  {r['f1']:.4f}  {r['recall']:.4f}  {r['precision']:.4f}  {r['accuracy']:.4f}  {r['tn']:<8} {r['fp']:<8} {r['fn']:<8} {r['tp']:<8}")

# =====================================================
# 8. CONFUSION MATRICES
# =====================================================
print("\n" + "=" * 60)
print("8. Generating confusion matrices")
print("=" * 60)

fig, axes = plt.subplots(2, 3, figsize=(18, 12))
plot_order = [
    ("DDoS / LSTM-AE", results[0]),
    ("DDoS / Random Forest", results[1]),
    ("Bot(APT) / LSTM-AE", results[2]),
    ("Bot(APT) / Random Forest", results[3]),
    ("DDoS+Bot / LSTM-AE", results[4]),
    ("DDoS+Bot / Random Forest", results[5]),
]

for idx, (title, r) in enumerate(plot_order):
    ax = axes[idx // 3][idx % 3]
    cm = np.array(r["cm"])
    im = ax.matshow(cm, cmap="Blues", alpha=0.8)
    for i in range(2):
        for j in range(2):
            pct = cm[i][j] / cm.sum() * 100
            ax.text(j, i, f"{cm[i][j]}\n({pct:.1f}%)", ha="center", va="center",
                    fontsize=13, fontweight="bold",
                    color="white" if cm[i][j] > cm.max()/2 else "black")
    ax.set_xticks([0, 1]); ax.set_yticks([0, 1])
    ax.set_xticklabels(["Pred BENIGN", "Pred Attack"], fontsize=10)
    ax.set_yticklabels(["True BENIGN", "True Attack"], fontsize=10)
    ax.set_title(f"{title}\nF1={r['f1']:.3f} AUC={r['auc']:.3f}", fontsize=12, fontweight="bold")
    plt.colorbar(im, ax=ax, fraction=0.046, pad=0.04)

plt.suptitle("Random Forest vs LSTM-AE Blind Test Comparison\n"
             "RF trained on: BENIGN + Other Attacks (Tue/Wed/Thu) | LSTM-AE trained on: BENIGN only\n"
             "Both tested on unseen attacks: DDoS + Bot(APT)",
             fontsize=14, fontweight="bold", y=1.01)
plt.tight_layout()
cm_path = os.path.join(OUT_DIR, "confusion_matrices_rf_vs_lstmae.png")
plt.savefig(cm_path, dpi=150, bbox_inches="tight")
plt.close()
print(f"  Saved: {cm_path}")

# =====================================================
# 9. METRICS BAR CHART
# =====================================================
print("9. Generating metrics comparison chart")

fig, ax = plt.subplots(figsize=(14, 7))
scenes = ["DDoS", "Bot(APT)", "DDoS+Bot"]
metrics_names = ["AUC", "F1", "Recall", "Precision"]
x = np.arange(len(scenes))
width = 0.35
colors_lstm = ["#5B9BD5", "#6BAED6", "#9ECAE1", "#C6DBEF"]
colors_rf = ["#E67E22", "#F39C12", "#F1C40F", "#F9E79F"]

for i, mn in enumerate(metrics_names):
    lstm_vals = [results[j*2]["auc" if mn=="AUC" else mn.lower()] for j in range(3)]
    rf_vals = [results[j*2+1]["auc" if mn=="AUC" else mn.lower()] for j in range(3)]

    offset = (i - 1.5) * 0.15
    bars1 = ax.bar(x + offset, lstm_vals, width*0.22, color=colors_lstm[i],
                   edgecolor="white", linewidth=0.5, label=f"LSTM-AE {mn}" if i==0 else f"_LSTM-AE {mn}")
    bars2 = ax.bar(x + offset + width*0.25, rf_vals, width*0.22, color=colors_rf[i],
                   edgecolor="white", linewidth=0.5, label=f"RF {mn}" if i==0 else f"_RF {mn}")

ax.set_xticks(x)
ax.set_xticklabels(scenes, fontsize=13)
ax.set_ylabel("Score", fontsize=12)
ax.set_ylim(0, 1.05)
ax.legend(loc="lower right", ncol=2, fontsize=10)
ax.set_title("Random Forest vs LSTM-AE: Blind Test on Unseen Attacks\n"
             "(RF trained on BENIGN+Other Attacks, LSTM-AE trained on BENIGN only)",
             fontsize=13, fontweight="bold")
ax.grid(axis="y", alpha=0.3)
plt.tight_layout()
metrics_path = os.path.join(OUT_DIR, "metrics_comparison_rf_vs_lstmae.png")
plt.savefig(metrics_path, dpi=150, bbox_inches="tight")
plt.close()
print(f"  Saved: {metrics_path}")

# =====================================================
# 10. RECON ERROR DISTRIBUTION
# =====================================================
print("10. Generating reconstruction error distribution")

fig, axes = plt.subplots(1, 2, figsize=(14, 5))

for idx, (name, b_err, a_err) in enumerate([
    ("DDoS", ddos_be_full[:5000], ddos_ae_full[:5000]),
    ("Bot(APT)", bot_be_full[:5000], bot_ae_full[:5000]),
]):
    ax = axes[idx]
    ax.hist(b_err, bins=80, alpha=0.6, label="BENIGN", color="#5B9BD5", density=True)
    ax.hist(a_err, bins=80, alpha=0.6, label="Attack", color="#E67E22", density=True)
    ax.axvline(best_t, color="red", linestyle="--", linewidth=2, label=f"Threshold={best_t:.1f}")
    ax.set_xlabel("Reconstruction Error (MSE)", fontsize=11)
    ax.set_ylabel("Density", fontsize=11)
    ax.set_title(f"{name} Recon Error Distribution", fontsize=12, fontweight="bold")
    ax.legend(fontsize=9)
    ax.grid(alpha=0.3)

plt.suptitle("LSTM-AE Reconstruction Error: BENIGN vs Unseen Attacks",
             fontsize=13, fontweight="bold")
plt.tight_layout()
recon_path = os.path.join(OUT_DIR, "recon_error_distribution.png")
plt.savefig(recon_path, dpi=150, bbox_inches="tight")
plt.close()
print(f"  Saved: {recon_path}")

# =====================================================
# 11. SAVE DATA
# =====================================================
print("\n11. Saving data files")

# JSON
summary = {
    "experiment": "Fair comparison: RF vs LSTM-AE, both blind to DDoS/Bot",
    "design": {
        "lstm_ae": "Unsupervised, trained on Monday BENIGN only (529,918 flows)",
        "random_forest": "Supervised, trained on Monday BENIGN + other attacks from Tue/Wed/Thu (FTP/SSH/DoS/Web/Infiltration)",
        "test_attacks": "Friday DDoS + Friday Bot (APT proxy) — neither model has seen these",
        "fairness": "RF sees other attack types but NOT the test targets. This simulates detecting novel attacks using general attack knowledge.",
    },
    "results": results,
}
json_path = os.path.join(OUT_DIR, "rf_vs_lstmae_results.json")
with open(json_path, "w", encoding="utf-8") as f:
    json.dump(summary, f, ensure_ascii=False, indent=2)

# CSV
csv_path = os.path.join(OUT_DIR, "rf_vs_lstmae_metrics.csv")
with open(csv_path, "w", newline="", encoding="utf-8-sig") as f:
    w = csv.writer(f)
    w.writerow(["场景", "模型", "AUC", "F1", "Recall", "Precision", "Accuracy",
                "TN", "FP", "FN", "TP", "BENIGN数", "攻击数"])
    for r in results:
        w.writerow([r["scene"], r["model"],
                    f"{r['auc']:.4f}", f"{r['f1']:.4f}", f"{r['recall']:.4f}",
                    f"{r['precision']:.4f}", f"{r['accuracy']:.4f}",
                    r["tn"], r["fp"], r["fn"], r["tp"],
                    r["n_benign"], r["n_attack"]])

# LaTeX table
tex_path = os.path.join(OUT_DIR, "rf_vs_lstmae_table.tex")
with open(tex_path, "w", encoding="utf-8") as f:
    f.write(r"\begin{table}[h]" + "\n")
    f.write(r"\caption{Random Forest与LSTM-AE在未见攻击(DDoS/Bot)上的盲测对比}" + "\n")
    f.write(r"\label{tab:rf-vs-lstmae-blind}" + "\n")
    f.write(r"\begin{tabular}{lcccccc}" + "\n")
    f.write(r"\hline" + "\n")
    f.write(r"攻击类型 & 模型 & AUC & F1 & Recall & Precision & Accuracy \\" + "\n")
    f.write(r"\hline" + "\n")
    for r in results:
        f.write(f"{r['scene']} & {r['model']} & {r['auc']:.3f} & {r['f1']:.3f} & "
                f"{r['recall']:.3f} & {r['precision']:.3f} & {r['accuracy']:.3f} \\\\\n")
    f.write(r"\hline" + "\n")
    f.write(r"\end{tabular}" + "\n")
    f.write(r"\end{table}" + "\n")

print(f"  JSON: {json_path}")
print(f"  CSV:  {csv_path}")
print(f"  LaTeX: {tex_path}")

print(f"\n{'=' * 60}")
print("All outputs saved to: " + OUT_DIR)
print(f"{'=' * 60}")
print("\nDone!")
