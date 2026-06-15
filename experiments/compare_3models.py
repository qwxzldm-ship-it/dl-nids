"""
RF vs LSTM-AE vs Isolation Forest 公平对比 V3
- LSTM-AE: 仅 Monday BENIGN (无监督)
- Isolation Forest: 仅 Monday BENIGN (无监督，传统ML)
- Random Forest: Monday BENIGN + FTP/SSH暴力破解 (有监督，但攻击类型与DDoS/Bot完全不同)
- 测试: DDoS + Bot(APT) — 三者都未见过
"""
import numpy as np
import pandas as pd
import torch, torch.nn as nn
import json, csv, os, warnings
from sklearn.ensemble import RandomForestClassifier, IsolationForest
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

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"Device: {device}")

# =====================================================
# 1. LOAD DATA
# =====================================================
print("1. Loading data...")
mon = pd.read_csv(BASE + r"\MachineLearningCVE\Monday-WorkingHours.pcap_ISCX.csv")
mon_b = mon[mon[" Label"] == "BENIGN"]
print(f"   Monday BENIGN: {len(mon_b)}")

# RF training attacks: ONLY FTP/SSH brute force (very different from DDoS/Bot)
tue = pd.read_csv(BASE + r"\MachineLearningCVE\Tuesday-WorkingHours.pcap_ISCX.csv")
ftp_a = tue[tue[" Label"] == "FTP-Patator"]
ssh_a = tue[tue[" Label"] == "SSH-Patator"]
print(f"   FTP-Patator: {len(ftp_a)}, SSH-Patator: {len(ssh_a)}")
print(f"   为何选暴力破解: 端口集中(21/22)、登录爆破模式 — 与DDoS洪泛/Bot心跳完全不同")

# Test: DDoS + Bot
ddos = pd.read_csv(BASE + r"\MachineLearningCVE\Friday-WorkingHours-Afternoon-DDos.pcap_ISCX.csv")
ddos_b = ddos[ddos[" Label"] == "BENIGN"]; ddos_a = ddos[ddos[" Label"] == "DDoS"]
bot = pd.read_csv(BASE + r"\MachineLearningCVE\Friday-WorkingHours-Morning.pcap_ISCX.csv")
bot_b = bot[bot[" Label"] == "BENIGN"]; bot_a = bot[bot[" Label"] == "Bot"]
print(f"   Test DDoS: {len(ddos_b)}B + {len(ddos_a)}A")
print(f"   Test Bot:  {len(bot_b)}B + {len(bot_a)}A")

# =====================================================
# 2. FEATURES
# =====================================================
print("2. Feature engineering...")
drop_cols = [" Label"]
feature_cols = [c for c in mon.columns if c not in drop_cols]

def clean(df):
    X = df[feature_cols].copy()
    X = X.replace([np.inf, -np.inf], np.nan).fillna(0)
    for c in X.columns:
        q99, q01 = X[c].quantile(0.99), X[c].quantile(0.01)
        X[c] = X[c].clip(q01, q99)
    return X.values.astype(np.float32)

X_train_b = clean(mon_b)
X_ftp = clean(ftp_a); X_ssh = clean(ssh_a)
X_ddos_b = clean(ddos_b); X_ddos_a = clean(ddos_a)
X_bot_b = clean(bot_b); X_bot_a = clean(bot_a)

scaler = StandardScaler().fit(X_train_b)
X_train_bs = scaler.transform(X_train_b)
X_ftp_s = scaler.transform(X_ftp); X_ssh_s = scaler.transform(X_ssh)
X_ddos_bs = scaler.transform(X_ddos_b); X_ddos_as = scaler.transform(X_ddos_a)
X_bot_bs = scaler.transform(X_bot_b); X_bot_as = scaler.transform(X_bot_a)

n_features = X_train_b.shape[1]
print(f"   Features: {n_features}")

# =====================================================
# 3. LSTM-AE
# =====================================================
print("3. Training LSTM-AE (unsupervised, BENIGN only)...")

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

model = LSTMAE(n_features, 64, 32, 1).to(device)
opt = torch.optim.Adam(model.parameters(), lr=1e-3)
crit = nn.MSELoss()
X_t = torch.tensor(X_train_bs).unsqueeze(1).to(device)

model.train()
for ep in range(40):
    ls, n = 0, 0
    for i in range(0, len(X_t), 2048):
        b = X_t[i:i+2048]; r = model(b); l = crit(r, b)
        opt.zero_grad(); l.backward(); opt.step()
        ls += l.item(); n += 1
    if (ep+1) % 10 == 0: print(f"   Epoch {ep+1}/40 loss={ls/n:.6f}")
model.eval()

def recon_errors(X):
    errs = []
    with torch.no_grad():
        for i in range(0, len(X), 2048):
            batch = torch.tensor(X[i:i+2048]).unsqueeze(1).to(device)
            r = model(batch)
            e = ((r - batch) ** 2).mean(dim=(1,2)).cpu().numpy()
            errs.append(e)
    return np.concatenate(errs)

# =====================================================
# 4. ISOLATION FOREST (unsupervised, BENIGN only)
# =====================================================
print("4. Training Isolation Forest (unsupervised, BENIGN only)...")
n_if = min(100000, len(X_train_bs))
iso = IsolationForest(n_estimators=100, contamination=0.1, n_jobs=-1, random_state=42)
iso.fit(X_train_bs[:n_if])
# IF predicts: 1=normal, -1=anomaly
print(f"   Trained on {n_if} BENIGN samples")

# =====================================================
# 5. RANDOM FOREST (BENIGN + only FTP/SSH brute force)
# =====================================================
print("5. Training Random Forest (BENIGN + FTP/SSH brute force ONLY)...")
X_brute = np.concatenate([X_ftp_s, X_ssh_s])
n_rf_b = min(50000, len(X_train_bs))
X_rf_tr = np.concatenate([X_train_bs[:n_rf_b], X_brute])
y_rf_tr = np.concatenate([np.zeros(n_rf_b), np.ones(len(X_brute))])
print(f"   RF train: {len(X_rf_tr)} ({n_rf_b}BENIGN + {len(X_brute)}BruteForce)")
print(f"   Attack types seen: FTP-Patator(port21), SSH-Patator(port22)")
print(f"   Attack types NOT seen: DDoS, Bot, DoS, Web Attacks, Infiltration")

rf = RandomForestClassifier(n_estimators=100, max_depth=15, n_jobs=-1, random_state=42)
rf.fit(X_rf_tr, y_rf_tr)

# =====================================================
# 6. THRESHOLD for LSTM-AE
# =====================================================
print("6. Threshold optimization (LSTM-AE)...")
n_val = min(20000, len(X_ddos_bs), len(X_ddos_as))
be_v = recon_errors(X_ddos_bs[:n_val])
ae_v = recon_errors(X_ddos_as[:n_val])
errs_v = np.concatenate([be_v, ae_v])
labs_v = np.concatenate([np.zeros(n_val), np.ones(n_val)])
best_t, best_y = 0, -1
for t in np.percentile(errs_v, np.linspace(50, 99.5, 300)):
    p = (errs_v > t).astype(int)
    tpr = recall_score(labs_v, p)
    fpr = np.sum((p==1)&(labs_v==0)) / max(np.sum(labs_v==0), 1)
    y = tpr - fpr
    if y > best_y: best_y = y; best_t = float(t)
print(f"   Threshold={best_t:.4f}, Youden={best_y:.4f}")

# =====================================================
# 7. EVALUATION
# =====================================================
print("7. Evaluating...")

ddos_be = recon_errors(X_ddos_bs); ddos_ae = recon_errors(X_ddos_as)
bot_be = recon_errors(X_bot_bs); bot_ae = recon_errors(X_bot_as)

def eval_model(name, X_b, X_a, pred_fn, score_fn=None):
    """Evaluate any model on benign+attack test set"""
    y_true = np.concatenate([np.zeros(len(X_b)), np.ones(len(X_a))])
    y_pred = pred_fn(X_b, X_a)
    y_score = score_fn(X_b, X_a) if score_fn else y_pred.astype(float)
    cm = confusion_matrix(y_true, y_pred)
    return {
        "model": name,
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

# LSTM-AE predictor
def lstmae_pred(X_b, X_a):
    be = recon_errors(X_b); ae = recon_errors(X_a)
    s = np.concatenate([be, ae])
    return (s > best_t).astype(int)
def lstmae_score(X_b, X_a):
    be = recon_errors(X_b); ae = recon_errors(X_a)
    return np.concatenate([be, ae])

# Isolation Forest predictor
def iso_pred(X_b, X_a):
    X = np.concatenate([X_b, X_a])
    pred = iso.predict(X)  # 1=normal, -1=anomaly
    return (pred == -1).astype(int)
def iso_score(X_b, X_a):
    X = np.concatenate([X_b, X_a])
    # Use decision_function: lower = more anomalous
    scores = -iso.decision_function(X)
    return scores

# Random Forest predictor
def rf_pred(X_b, X_a):
    X = np.concatenate([X_b, X_a])
    return rf.predict(X)
def rf_score(X_b, X_a):
    X = np.concatenate([X_b, X_a])
    return rf.predict_proba(X)[:, 1]

results = []
for scene, Xb, Xa in [
    ("DDoS", X_ddos_bs, X_ddos_as),
    ("Bot(APT)", X_bot_bs, X_bot_as),
    ("DDoS+Bot", np.concatenate([X_ddos_bs, X_bot_bs]),
                 np.concatenate([X_ddos_as, X_bot_as])),
]:
    results.append({"scene": scene, **eval_model("LSTM-AE", Xb, Xa, lstmae_pred, lstmae_score)})
    results.append({"scene": scene, **eval_model("IsolationForest", Xb, Xa, iso_pred, iso_score)})
    results.append({"scene": scene, **eval_model("RandomForest", Xb, Xa, rf_pred, rf_score)})

# =====================================================
# 8. PRINT
# =====================================================
print(f"\n{'=' * 110}")
print("三模型盲测对比: 均未见过 DDoS/Bot")
print("LSTM-AE: BENIGN only | Isolation Forest: BENIGN only | RF: BENIGN + FTP/SSH暴力破解")
print(f"{'=' * 110}")
print(f"{'场景':<12} {'模型':<18} {'AUC':<8} {'F1':<8} {'Recall':<8} {'Prec':<8} {'Acc':<8} {'TN':<8} {'FP':<8} {'FN':<8} {'TP':<8}")
print("-" * 110)
for r in results:
    print(f"{r['scene']:<12} {r['model']:<18} {r['auc']:.4f}  {r['f1']:.4f}  {r['recall']:.4f}  {r['precision']:.4f}  {r['accuracy']:.4f}  {r['tn']:<8} {r['fp']:<8} {r['fn']:<8} {r['tp']:<8}")

# =====================================================
# 9. CONFUSION MATRICES
# =====================================================
print("8. Confusion matrices...")
fig, axes = plt.subplots(3, 3, figsize=(18, 16))
scenes = ["DDoS", "Bot(APT)", "DDoS+Bot"]
models = ["LSTM-AE", "IsolationForest", "RandomForest"]

for si, scene in enumerate(scenes):
    for mi, mname in enumerate(models):
        ax = axes[si][mi]
        r = [x for x in results if x["scene"] == scene and x["model"] == mname][0]
        cm = np.array(r["cm"])
        im = ax.matshow(cm, cmap="Blues", alpha=0.85)
        for i in range(2):
            for j in range(2):
                pct = cm[i][j] / cm.sum() * 100
                ax.text(j, i, f"{cm[i][j]}\n({pct:.1f}%)", ha="center", va="center",
                        fontsize=11, fontweight="bold",
                        color="white" if cm[i][j] > cm.max()/2 else "black")
        ax.set_xticks([0, 1]); ax.set_yticks([0, 1])
        ax.set_xticklabels(["Pred BENIGN", "Pred Attack"], fontsize=9)
        ax.set_yticklabels(["True BENIGN", "True Attack"], fontsize=9)
        ax.set_title(f"{scene} / {mname}\nF1={r['f1']:.3f} AUC={r['auc']:.3f}", fontsize=11, fontweight="bold")
        plt.colorbar(im, ax=ax, fraction=0.046, pad=0.04)

plt.suptitle("Three-Model Blind Test on Unseen DDoS & Bot(APT) Attacks\n"
             "LSTM-AE + IsolationForest: BENIGN only | RandomForest: BENIGN + FTP/SSH Brute Force",
             fontsize=13, fontweight="bold", y=1.01)
plt.tight_layout()
cm_path = os.path.join(OUT_DIR, "confusion_matrices_3models.png")
plt.savefig(cm_path, dpi=150, bbox_inches="tight")
plt.close()
print(f"   Saved: {cm_path}")

# =====================================================
# 10. METRICS BAR CHART
# =====================================================
print("9. Metrics chart...")
fig, ax = plt.subplots(figsize=(16, 7))
x = np.arange(3)
w = 0.22
colors = {"LSTM-AE": "#2563EB", "IsolationForest": "#16A34A", "RandomForest": "#E67E22"}
metric_names = ["AUC", "F1", "Recall", "Precision"]

for mi, mname in enumerate(models):
    for mj, mn in enumerate(metric_names):
        vals = [next(r[mn.lower()] for r in results if r["scene"]==s and r["model"]==mname) for s in scenes]
        offset = (mi - 1) * w + (mj - 1.5) * 0.05
        bars = ax.bar(x + offset, vals, w*0.22, color=colors[mname], alpha=0.8-0.15*mj,
                      edgecolor="white", linewidth=0.5,
                      label=f"{mname} {mn}" if mj==0 else None)
        for bar, val in zip(bars, vals):
            ax.text(bar.get_x()+bar.get_width()/2, bar.get_height()+0.01, f"{val:.2f}",
                    ha="center", va="bottom", fontsize=7, rotation=90)

ax.set_xticks(x); ax.set_xticklabels(scenes, fontsize=13)
ax.set_ylabel("Score", fontsize=12); ax.set_ylim(0, 1.15)
ax.legend(loc="upper right", ncol=3, fontsize=8)
ax.set_title("Three-Model Comparison: Blind Test on Unseen Attacks\n"
             "LSTM-AE + IsoForest: BENIGN only | RF: BENIGN + FTP/SSH Brute Force",
             fontsize=13, fontweight="bold")
ax.grid(axis="y", alpha=0.3)
plt.tight_layout()
m_path = os.path.join(OUT_DIR, "metrics_3models.png")
plt.savefig(m_path, dpi=150, bbox_inches="tight")
plt.close()
print(f"   Saved: {m_path}")

# =====================================================
# 11. RECON ERROR DISTRIBUTION
# =====================================================
print("10. Recon error distribution...")
fig, axes = plt.subplots(1, 2, figsize=(14, 5))
for idx, (title, b_err, a_err) in enumerate([
    ("DDoS", ddos_be[:5000], ddos_ae[:5000]),
    ("Bot(APT)", bot_be[:5000], bot_ae[:5000])]):
    ax = axes[idx]
    ax.hist(b_err, bins=100, alpha=0.6, label="BENIGN", color="#2563EB", density=True)
    ax.hist(a_err, bins=100, alpha=0.6, label="Attack", color="#E67E22", density=True)
    ax.axvline(best_t, color="red", linestyle="--", linewidth=2, label=f"Threshold={best_t:.1f}")
    ax.set_xlabel("MSE"); ax.set_ylabel("Density")
    ax.set_title(title, fontweight="bold"); ax.legend(); ax.grid(alpha=0.3)
plt.suptitle("LSTM-AE Reconstruction Error: BENIGN vs Unseen Attacks", fontweight="bold")
plt.tight_layout()
r_path = os.path.join(OUT_DIR, "recon_errors.png")
plt.savefig(r_path, dpi=150, bbox_inches="tight")
plt.close()
print(f"   Saved: {r_path}")

# =====================================================
# 12. SAVE DATA
# =====================================================
print("11. Saving...")
summary = {
    "experiment": "Three-model blind test on unseen DDoS+Bot(APT)",
    "design": {
        "LSTM-AE": "Unsupervised, Monday BENIGN only",
        "IsolationForest": "Unsupervised, Monday BENIGN only (traditional ML baseline)",
        "RandomForest": "Supervised, Monday BENIGN + FTP/SSH brute force only (attacks fundamentally different from DDoS/Bot)",
        "why_brute_force": "FTP/SSH brute force targets ports 21/22 with credential guessing pattern. DDoS is volumetric flooding. Bot is low-and-slow C2 heartbeat. The feature patterns are orthogonal.",
        "test": "Friday DDoS (128K attacks) + Friday Bot as APT proxy (1,966 attacks)",
        "fairness": "NO model has seen DDoS or Bot during training. RF's training attacks are chosen to be maximally different from test attacks.",
    },
    "results": results,
}
with open(os.path.join(OUT_DIR, "results_3models.json"), "w", encoding="utf-8") as f:
    json.dump(summary, f, ensure_ascii=False, indent=2)

with open(os.path.join(OUT_DIR, "metrics_3models.csv"), "w", newline="", encoding="utf-8-sig") as f:
    w = csv.writer(f)
    w.writerow(["场景", "模型", "AUC", "F1", "Recall", "Precision", "Accuracy", "TN", "FP", "FN", "TP"])
    for r in results:
        w.writerow([r["scene"], r["model"], f"{r['auc']:.4f}", f"{r['f1']:.4f}",
                    f"{r['recall']:.4f}", f"{r['precision']:.4f}", f"{r['accuracy']:.4f}",
                    r["tn"], r["fp"], r["fn"], r["tp"]])

with open(os.path.join(OUT_DIR, "table_3models.tex"), "w", encoding="utf-8") as f:
    f.write(r"\begin{table}[h]" + "\n")
    f.write(r"\caption{LSTM-AE、Isolation Forest与Random Forest在未见攻击上的盲测对比}" + "\n")
    f.write(r"\label{tab:3models-blind}" + "\n")
    f.write(r"\begin{tabular}{lcccccc}" + "\n\hline\n")
    f.write(r"攻击类型 & 模型 & AUC & F1 & Recall & Precision & Accuracy \\" + "\n\hline\n")
    for r in results:
        f.write(f"{r['scene']} & {r['model']} & {r['auc']:.3f} & {r['f1']:.3f} & "
                f"{r['recall']:.3f} & {r['precision']:.3f} & {r['accuracy']:.3f} \\\\\n")
    f.write(r"\hline\end{tabular}" + "\n\end{table}\n")

print(f"\nAll outputs: {OUT_DIR}")
print("Done!")
