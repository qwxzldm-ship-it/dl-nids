"""
两层评估：对消融实验中已完成的模型，重训并计算
  第一层 Binary：4 类攻击 vs Normal → P/R/F1
  第二层 5-Class：Macro F1 / Balanced Accuracy
"""
import json, time, warnings
from pathlib import Path
import numpy as np
import torch, torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset
from sklearn.metrics import (precision_recall_fscore_support, classification_report)

warnings.filterwarnings("ignore")

BASE = Path(r"D:\Claude  deepseek")
DATA_DIR = BASE / "实验生成数据" / "multiclass"
RESULT_DIR = BASE / "训练结果"
MODEL_DIR = BASE / "训练结果" / "checkpoints"
MODEL_DIR.mkdir(parents=True, exist_ok=True)

DEVICE, SEED, EPOCHS, BATCH, LR = "cuda", 42, 30, 8192, 1e-3
CLASSES = ["Normal", "DoS", "DDoS", "Bot", "Web Attack"]
INPUT_DIM, NUM_CLASSES = 77, 5

torch.manual_seed(SEED); np.random.seed(SEED)
torch.backends.cudnn.benchmark = True
torch.backends.cuda.matmul.allow_tf32 = True
torch.backends.cudnn.allow_tf32 = True

# Data
train = np.load(DATA_DIR / "train.npz")
test  = np.load(DATA_DIR / "test.npz")
X_train = np.nan_to_num(train["X"], nan=0.0)
X_test  = np.nan_to_num(test["X"],  nan=0.0)
y_test  = test["y"]

train_ds = TensorDataset(torch.tensor(X_train, dtype=torch.float32, device=DEVICE),
                         torch.tensor(train["y"], dtype=torch.long, device=DEVICE))
test_ds  = TensorDataset(torch.tensor(X_test,  dtype=torch.float32, device=DEVICE),
                         torch.tensor(y_test,  dtype=torch.long, device=DEVICE))
train_loader = DataLoader(train_ds, batch_size=BATCH, shuffle=True)
test_loader  = DataLoader(test_ds,  batch_size=BATCH)

criterion = nn.CrossEntropyLoss()

# ── Model builders (same as ablation script) ──
def build_cnn1d(hidden=64, dropout=0.3, num_conv=3, use_bn=True):
    layers = []
    in_ch = 1
    out_chs = [16, 32, 64][:num_conv]
    for oc in out_chs:
        layers.append(nn.Conv1d(in_ch, oc, 3, padding=1))
        if use_bn: layers.append(nn.BatchNorm1d(oc))
        layers.append(nn.ReLU())
        in_ch = oc
    conv = nn.Sequential(*layers)
    pool = nn.AdaptiveAvgPool1d(1)
    classifier = nn.Sequential(
        nn.Linear(out_chs[-1] if num_conv > 0 else INPUT_DIM, hidden),
        nn.ReLU(), nn.Dropout(dropout), nn.Linear(hidden, NUM_CLASSES))
    class Model(nn.Module):
        def __init__(self):
            super().__init__()
            self.conv = conv; self.pool = pool; self.classifier = classifier
        def forward(self, x):
            if x.dim() == 2: x = x.unsqueeze(1)
            if num_conv > 0: x = self.conv(x); x = self.pool(x).squeeze(-1)
            return self.classifier(x)
    return Model()

def build_lstm(hidden_dim=128, num_layers=2, dropout=0.3, bidirectional=True):
    lstm_out = hidden_dim * (2 if bidirectional else 1)
    lstm = nn.LSTM(INPUT_DIM, hidden_dim, num_layers, batch_first=True,
                   dropout=dropout if num_layers > 1 else 0, bidirectional=bidirectional)
    classifier = nn.Sequential(nn.Linear(lstm_out, hidden_dim), nn.ReLU(),
                               nn.Dropout(dropout), nn.Linear(hidden_dim, NUM_CLASSES))
    class Model(nn.Module):
        def __init__(self):
            super().__init__()
            self.lstm = lstm; self.classifier = classifier
        def forward(self, x):
            if x.dim() == 2: x = x.unsqueeze(1)
            out, (h_n, _) = self.lstm(x)
            last = torch.cat([h_n[-2], h_n[-1]], dim=-1) if self.lstm.bidirectional else h_n[-1]
            return self.classifier(last)
    return Model()

# ── Train ──
def train_model(model, name, lr=LR):
    model.to(DEVICE); model.train()
    opt = torch.optim.Adam(model.parameters(), lr=lr)
    t0 = time.time()
    for ep in range(1, EPOCHS + 1):
        for X, y in train_loader:
            opt.zero_grad(); loss = criterion(model(X), y)
            loss.backward(); opt.step()
    print(f"  {name} done ({time.time()-t0:.0f}s)")
    return model

# ── Two-tier eval ──
@torch.no_grad()
def two_tier_eval(model, name):
    model.eval()
    yp, yt = [], []
    for X, y in test_loader:
        yp.append(model(X).argmax(1).cpu().numpy())
        yt.append(y.cpu().numpy())
    y_pred = np.concatenate(yp); y_true = np.concatenate(yt)

    # Tier 1: Binary (Attack vs Normal)
    y_true_bin = (y_true != 0).astype(int)  # 0=Normal, 1=Attack
    y_pred_bin = (y_pred != 0).astype(int)
    bp, br, bf1, _ = precision_recall_fscore_support(y_true_bin, y_pred_bin, average='binary')

    # Tier 2: 5-class per-class metrics
    mp, mr, mf1, _ = precision_recall_fscore_support(y_true, y_pred, labels=range(5), zero_division=0)
    macro_p, macro_r, macro_f1 = mp.mean(), mr.mean(), mf1.mean()
    # Per-class accuracy / recall / precision / f1
    per_class = {}
    for i, cls_name in enumerate(CLASSES):
        mask = y_true == i
        per_class[cls_name] = {
            "precision": round(mp[i], 4),
            "recall":    round(mr[i], 4),
            "f1_score":  round(mf1[i], 4),
            "accuracy":  round((y_pred[mask] == i).mean(), 4) if mask.sum() > 0 else 0.0,
            "support":   int(mask.sum()),
        }
    balanced_acc = np.mean([per_class[c]["recall"] for c in CLASSES])

    # 攻击流量内部的 4-class 指标（排除 Normal）
    atk_mask_true = y_true != 0
    atk_mask_pred = y_pred != 0
    both_atk = atk_mask_true & atk_mask_pred
    atk_accuracy = (y_true[both_atk] == y_pred[both_atk]).mean() if both_atk.sum() > 0 else 0.0
    atk_coverage = atk_mask_pred.sum() / atk_mask_true.sum()  # 攻击被检出的比例

    return {
        "binary": {"precision": round(bp, 4), "recall": round(br, 4), "f1": round(bf1, 4)},
        "5class_macro": {"precision": round(macro_p, 4), "recall": round(macro_r, 4), "f1": round(macro_f1, 4)},
        "balanced_accuracy": round(balanced_acc, 4),
        "per_class": per_class,
        "attack_detection_coverage": round(atk_coverage, 4),
    }

# ── All experiment configs ──
experiments = []

# CNN-1D
for variant, kw, tr_kw in [
    ("Baseline",    {"hidden": 64, "dropout": 0.3, "num_conv": 3, "use_bn": True},  {"lr": LR}),
    ("No BN",       {"hidden": 64, "dropout": 0.3, "num_conv": 3, "use_bn": False}, {"lr": LR}),
    ("2 Conv",      {"hidden": 64, "dropout": 0.3, "num_conv": 2, "use_bn": True},  {"lr": LR}),
    ("No Dropout",  {"hidden": 64, "dropout": 0.0, "num_conv": 3, "use_bn": True},  {"lr": LR}),
    ("LR 0.01",     {"hidden": 64, "dropout": 0.3, "num_conv": 3, "use_bn": True},  {"lr": 0.01}),
    ("LR 0.0001",   {"hidden": 64, "dropout": 0.3, "num_conv": 3, "use_bn": True},  {"lr": 0.0001}),
    ("Hidden 32",   {"hidden": 32, "dropout": 0.3, "num_conv": 3, "use_bn": True},  {"lr": LR}),
    ("Hidden 128",  {"hidden": 128, "dropout": 0.3, "num_conv": 3, "use_bn": True},  {"lr": LR}),
]:
    experiments.append(("CNN-1D", variant, kw, tr_kw))

# LSTM
for variant, kw, tr_kw in [
    ("Baseline",       {"hidden_dim": 128, "num_layers": 2, "dropout": 0.3, "bidirectional": True},  {"lr": LR}),
    ("Unidirectional", {"hidden_dim": 128, "num_layers": 2, "dropout": 0.3, "bidirectional": False}, {"lr": LR}),
    ("1 Layer",        {"hidden_dim": 128, "num_layers": 1, "dropout": 0.3, "bidirectional": True},  {"lr": LR}),
    ("No Dropout",     {"hidden_dim": 128, "num_layers": 2, "dropout": 0.0, "bidirectional": True},  {"lr": LR}),
    ("LR 0.01",        {"hidden_dim": 128, "num_layers": 2, "dropout": 0.3, "bidirectional": True},  {"lr": 0.01}),
    ("LR 0.0001",      {"hidden_dim": 128, "num_layers": 2, "dropout": 0.3, "bidirectional": True},  {"lr": 0.0001}),
    ("Hidden 64",      {"hidden_dim": 64,  "num_layers": 2, "dropout": 0.3, "bidirectional": True},  {"lr": LR}),
    ("Hidden 256",     {"hidden_dim": 256, "num_layers": 2, "dropout": 0.3, "bidirectional": True},  {"lr": LR}),
]:
    experiments.append(("LSTM", variant, kw, tr_kw))

# ── Main ──
def main():
    results = {}
    print(f"Total: {len(experiments)} experiments\n")

    for model_name, variant, kw, tr_kw in experiments:
        exp_name = f"{model_name} | {variant}"
        print(f"\n{'='*60}")
        print(f"  {exp_name}")
        print(f"{'='*60}")

        try:
            if model_name == "CNN-1D":
                model = build_cnn1d(**kw)
            else:
                model = build_lstm(**kw)
            model = train_model(model, exp_name, **tr_kw)
            r = two_tier_eval(model, exp_name)
            results[exp_name] = r
            # 保存模型权重
            safe_name = exp_name.replace(" | ", "_").replace(" ", "_")
            torch.save(model.state_dict(), MODEL_DIR / f"{safe_name}.pt")
            print(f"  Binary F1={r['binary']['f1']:.4f}  BalancedAcc={r['balanced_accuracy']:.4f}  5-MacroF1={r['5class_macro']['f1']:.4f}")
            print(f"  Per-class: " + " | ".join(f"{c}:P={r['per_class'][c]['precision']:.3f} R={r['per_class'][c]['recall']:.3f} F1={r['per_class'][c]['f1_score']:.3f}" for c in CLASSES))
            print(f"  Model saved: {safe_name}.pt")
            # 增量保存 JSON
            out_path = RESULT_DIR / "two_tier_results.json"
            with open(out_path, "w", encoding="utf-8") as f:
                json.dump(results, f, indent=2, ensure_ascii=False)
            del model; torch.cuda.empty_cache()
        except Exception as e:
            print(f"  ERROR: {e}")
            results[exp_name] = {"error": str(e)}

    # Save
    out_path = RESULT_DIR / "two_tier_results.json"
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(results, f, indent=2, ensure_ascii=False)
    print(f"\nSaved: {out_path}")

    # Summary table
    print(f"\n{'='*90}")
    print(f"  {'Experiment':<30s} {'Binary F1':>10s} {'5-MacroF1':>10s} {'BalAcc':>8s} {'AtkCov':>8s}")
    print(f"  {'-'*66}")
    for exp_name, r in sorted(results.items(), key=lambda x: x[1].get('binary',{}).get('f1',0), reverse=True):
        if "error" in r:
            print(f"  {exp_name:<30s} ERROR: {r['error'][:30]}")
        else:
            print(f"  {exp_name:<30s} {r['binary']['f1']:>10.4f} {r['5class_macro_f1']:>10.4f} {r['balanced_accuracy']:>8.4f} {r['attack_detection_coverage']:>8.4f}")

if __name__ == "__main__":
    main()
