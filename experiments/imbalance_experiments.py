"""CNN-1D class imbalance experiments: Baseline vs Oversampling vs Undersampling."""
import json, time, warnings
from pathlib import Path
import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset
from sklearn.metrics import (accuracy_score, precision_score, recall_score,
                             f1_score, roc_auc_score, confusion_matrix,
                             classification_report)

warnings.filterwarnings("ignore")

BASE = Path(r"D:\Claude  deepseek")
DATA_DIR = BASE / "实验生成数据" / "multiclass"
RESULT_DIR = BASE / "训练结果"
RESULT_DIR.mkdir(parents=True, exist_ok=True)

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
SEED = 42
EPOCHS = 80
BATCH = 256
LR = 1e-3
INPUT_DIM = 77
NUM_CLASSES = 5
CLASS_NAMES = ["Normal", "DoS", "DDoS", "Bot", "Web Attack"]

torch.manual_seed(SEED)
np.random.seed(SEED)
print(f"Device: {DEVICE} | Epochs: {EPOCHS} | LR: {LR}")

# ======================== Load Data ========================
train = np.load(DATA_DIR / "train.npz")
val = np.load(DATA_DIR / "val.npz")
test = np.load(DATA_DIR / "test.npz")

X_train_raw = np.nan_to_num(train["X"], nan=0.0)
y_train_raw = train["y"]
X_val = np.nan_to_num(val["X"], nan=0.0)
y_val = val["y"]
X_test = np.nan_to_num(test["X"], nan=0.0)
y_test = test["y"]

print(f"\nOriginal training distribution:")
for i, name in enumerate(CLASS_NAMES):
    print(f"  {name}: {(y_train_raw == i).sum():,}")

val_ds = TensorDataset(torch.tensor(X_val, dtype=torch.float32),
                       torch.tensor(y_val, dtype=torch.long))
test_ds = TensorDataset(torch.tensor(X_test, dtype=torch.float32),
                        torch.tensor(y_test, dtype=torch.long))
val_loader = DataLoader(val_ds, batch_size=BATCH)
test_loader = DataLoader(test_ds, batch_size=BATCH)

# ======================== Resampling Strategies ========================
def create_baseline():
    """Original imbalanced data."""
    return X_train_raw.copy(), y_train_raw.copy()

def create_oversample_smote():
    """SMOTE oversample minority classes (Bot, Web Attack) to ~10,000 each."""
    from imblearn.over_sampling import SMOTE

    # Target counts: bring Bot(865) and WebAtk(1286) up to match majority scale
    # SMOTE sampling_strategy: dict mapping class → target count
    sampling_strategy = {
        3: 10000,  # Bot: 865 → 10,000
        4: 10000,  # Web Attack: 1286 → 10,000
    }
    smote = SMOTE(sampling_strategy=sampling_strategy, random_state=SEED, k_neighbors=5)
    X_res, y_res = smote.fit_resample(X_train_raw, y_train_raw)
    return X_res, y_res

def create_undersample():
    """Random undersample majority classes to ~2,000 each."""
    from imblearn.under_sampling import RandomUnderSampler

    sampling_strategy = {
        0: 2000,  # Normal: 17049 → 2000
        1: 2000,  # DoS: 13262 → 2000
        2: 2000,  # DDoS: 14999 → 2000
        3: 865,   # Bot: keep as-is (too few already)
        4: 1286,  # Web Attack: keep as-is
    }
    rus = RandomUnderSampler(sampling_strategy=sampling_strategy, random_state=SEED)
    X_res, y_res = rus.fit_resample(X_train_raw, y_train_raw)
    return X_res, y_res

def create_hybrid():
    """SMOTE minority to 5,000 + undersample majority to 5,000."""
    from imblearn.over_sampling import SMOTE
    from imblearn.under_sampling import RandomUnderSampler
    from imblearn.pipeline import Pipeline

    over = SMOTE(sampling_strategy={3: 5000, 4: 5000}, random_state=SEED, k_neighbors=5)
    under = RandomUnderSampler(sampling_strategy={0: 5000, 1: 5000, 2: 5000}, random_state=SEED)
    pipeline = Pipeline([('over', over), ('under', under)])
    X_res, y_res = pipeline.fit_resample(X_train_raw, y_train_raw)
    return X_res, y_res

# ======================== CNN-1D Model ========================
class CNN1D(nn.Module):
    def __init__(self, input_dim=77, num_classes=5, hidden=64):
        super().__init__()
        self.conv = nn.Sequential(
            nn.Conv1d(1, 16, kernel_size=3, padding=1), nn.BatchNorm1d(16), nn.ReLU(),
            nn.Conv1d(16, 32, kernel_size=3, padding=1), nn.BatchNorm1d(32), nn.ReLU(),
            nn.Conv1d(32, 64, kernel_size=3, padding=1), nn.BatchNorm1d(64), nn.ReLU(),
        )
        self.pool = nn.AdaptiveAvgPool1d(1)
        self.classifier = nn.Sequential(
            nn.Linear(64, hidden), nn.ReLU(), nn.Dropout(0.3),
            nn.Linear(hidden, num_classes),
        )

    def forward(self, x):
        if x.dim() == 2:
            x = x.unsqueeze(1)
        x = self.conv(x)
        x = self.pool(x).squeeze(-1)
        return self.classifier(x)

    def count_params(self):
        return sum(p.numel() for p in self.parameters() if p.requires_grad)

# ======================== Training ========================
def train_epoch(model, loader, optimizer, criterion):
    model.train()
    total_loss, correct, total = 0.0, 0, 0
    for X, y in loader:
        X, y = X.to(DEVICE), y.to(DEVICE)
        optimizer.zero_grad()
        loss = criterion(model(X), y)
        loss.backward()
        optimizer.step()
        total_loss += loss.item() * X.size(0)
        pred = model(X).argmax(1)
        correct += (pred == y).sum().item()
        total += X.size(0)
    return total_loss / total, correct / total

@torch.no_grad()
def evaluate(model, loader):
    model.eval()
    all_preds, all_labels, all_probs = [], [], []
    for X, y in loader:
        X, y = X.to(DEVICE), y.to(DEVICE)
        logits = model(X)
        probs = torch.softmax(logits, dim=1)
        all_preds.extend(logits.argmax(1).cpu().numpy())
        all_labels.extend(y.cpu().numpy())
        all_probs.extend(probs.cpu().numpy())

    all_preds = np.array(all_preds)
    all_labels = np.array(all_labels)
    all_probs = np.array(all_probs)

    cm = confusion_matrix(all_labels, all_preds)
    report = classification_report(all_labels, all_preds, target_names=CLASS_NAMES, digits=4)

    per_class = {}
    for i, name in enumerate(CLASS_NAMES):
        tp = cm[i, i]
        fp = cm[:, i].sum() - tp
        fn = cm[i, :].sum() - tp
        per_class[name] = {
            "Precision": round(float(tp / (tp + fp)) if (tp + fp) > 0 else 0.0, 4),
            "Recall": round(float(tp / (tp + fn)) if (tp + fn) > 0 else 0.0, 4),
            "F1": round(float(2 * tp / (2 * tp + fp + fn)) if (2 * tp + fp + fn) > 0 else 0.0, 4),
            "Support": int((all_labels == i).sum()),
        }

    acc = accuracy_score(all_labels, all_preds)
    macro_p = precision_score(all_labels, all_preds, average="macro", zero_division=0)
    macro_r = recall_score(all_labels, all_preds, average="macro", zero_division=0)
    macro_f1 = f1_score(all_labels, all_preds, average="macro", zero_division=0)
    weighted_f1 = f1_score(all_labels, all_preds, average="weighted", zero_division=0)

    try:
        auc = roc_auc_score(all_labels, all_probs, multi_class="ovr", average="macro")
    except ValueError:
        auc = 0.5

    return {
        "Accuracy": round(float(acc), 4),
        "Precision_macro": round(float(macro_p), 4),
        "Recall_macro": round(float(macro_r), 4),
        "F1_macro": round(float(macro_f1), 4),
        "F1_weighted": round(float(weighted_f1), 4),
        "AUC_ovr": round(float(auc), 4),
        "per_class": per_class,
        "confusion_matrix": cm.tolist(),
    }, report

def train_and_eval(strategy_name, X_train_res, y_train_res):
    print(f"\n{'='*60}")
    print(f"  Strategy: {strategy_name}")
    print(f"  Training samples: {len(X_train_res):,}")
    for i, name in enumerate(CLASS_NAMES):
        print(f"    {name}: {(y_train_res == i).sum():,}")
    print(f"{'='*60}")

    train_ds = TensorDataset(
        torch.tensor(X_train_res, dtype=torch.float32),
        torch.tensor(y_train_res, dtype=torch.long))
    train_loader = DataLoader(train_ds, batch_size=BATCH, shuffle=True)

    model = CNN1D(INPUT_DIM, NUM_CLASSES)
    model.to(DEVICE)
    print(f"  Model params: {model.count_params():,}")

    optimizer = torch.optim.Adam(model.parameters(), lr=LR)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, EPOCHS)
    criterion = nn.CrossEntropyLoss()

    best_val_f1 = 0.0
    best_state = None
    history = {"train_loss": [], "train_acc": [], "val_f1": []}

    t0 = time.time()
    for epoch in range(1, EPOCHS + 1):
        train_loss, train_acc = train_epoch(model, train_loader, optimizer, criterion)
        scheduler.step()

        r, _ = evaluate(model, val_loader)
        val_f1 = r["F1_weighted"]
        history["train_loss"].append(round(train_loss, 6))
        history["train_acc"].append(round(train_acc, 4))
        history["val_f1"].append(round(val_f1, 4))

        if val_f1 > best_val_f1:
            best_val_f1 = val_f1
            best_state = {k: v.clone() for k, v in model.state_dict().items()}

        if epoch % 20 == 0 or epoch == EPOCHS:
            print(f"  Epoch {epoch:3d}/{EPOCHS} | loss={train_loss:.4f} | "
                  f"train_acc={train_acc:.4f} | val_f1={val_f1:.4f}")

    elapsed = time.time() - t0
    model.load_state_dict(best_state)

    # Final evaluation on test set
    test_metrics, test_report = evaluate(model, test_loader)
    print(f"\n  Best val F1={best_val_f1:.4f} | Test Acc={test_metrics['Accuracy']:.4f} | "
          f"Test F1_macro={test_metrics['F1_macro']:.4f} | Time={elapsed:.1f}s")

    # Per-class F1
    print(f"  Per-class F1: ", end="")
    for name in CLASS_NAMES:
        f1 = test_metrics["per_class"][name]["F1"]
        print(f"{name}={f1:.4f}  ", end="")
    print()

    return {
        "strategy": strategy_name,
        "train_distribution": {CLASS_NAMES[i]: int((y_train_res == i).sum()) for i in range(NUM_CLASSES)},
        "train_samples": len(X_train_res),
        "val_best_f1": round(best_val_f1, 4),
        "test_metrics": test_metrics,
        "test_report": test_report,
        "history": history,
        "time_s": round(elapsed, 1),
        "model_params": model.count_params(),
    }

# ======================== Main ========================
def main():
    print("\n" + "=" * 70)
    print("  CNN-1D Class Imbalance Experiments")
    print("  Strategies: Baseline | SMOTE Oversampling | Random Undersampling | Hybrid")
    print("=" * 70)

    strategies = [
        ("Baseline (Imbalanced)", create_baseline),
        ("SMOTE Oversampling", create_oversample_smote),
        ("Random Undersampling", create_undersample),
        ("Hybrid (SMOTE + Undersample)", create_hybrid),
    ]

    all_results = []
    for name, fn in strategies:
        X_res, y_res = fn()
        result = train_and_eval(name, X_res, y_res)
        all_results.append(result)

    # ======================== Summary ========================
    print("\n" + "=" * 90)
    print("  Summary: Test Set Results")
    print("=" * 90)

    header = f"{'Strategy':<30}{'Acc':>8}{'F1_macro':>10}{'F1_w':>8}{'AUC':>8}{'Time':>8}"
    for cn in CLASS_NAMES:
        header += f"{cn:>10}"
    print(header)
    print("-" * len(header))

    for r in all_results:
        m = r["test_metrics"]
        line = (f"{r['strategy']:<30}{m['Accuracy']:>8.4f}{m['F1_macro']:>10.4f}"
                f"{m['F1_weighted']:>8.4f}{m['AUC_ovr']:>8.4f}{r['time_s']:>8.1f}")
        for cn in CLASS_NAMES:
            line += f"{m['per_class'][cn]['F1']:>10.4f}"
        print(line)

    # Focus on minority classes
    print(f"\n{'='*60}")
    print("  Minority Class Focus: Bot & Web Attack F1")
    print(f"{'='*60}")
    print(f"{'Strategy':<30}{'Bot F1':>10}{'Bot Recall':>12}{'WebAtk F1':>10}{'WebAtk Recall':>12}")
    print("-" * 64)
    for r in all_results:
        pc = r["test_metrics"]["per_class"]
        print(f"{r['strategy']:<30}{pc['Bot']['F1']:>10.4f}{pc['Bot']['Recall']:>12.4f}"
              f"{pc['Web Attack']['F1']:>10.4f}{pc['Web Attack']['Recall']:>12.4f}")

    # ======================== Save Results ========================
    output = {
        "experiment": "CNN-1D Class Imbalance: Oversampling vs Undersampling",
        "config": {"epochs": EPOCHS, "batch_size": BATCH, "lr": LR, "seed": SEED,
                   "device": DEVICE, "input_dim": INPUT_DIM, "num_classes": NUM_CLASSES},
        "original_distribution": {CLASS_NAMES[i]: int((y_train_raw == i).sum()) for i in range(NUM_CLASSES)},
        "results": all_results,
    }

    json_path = RESULT_DIR / "imbalance_results.json"
    with open(json_path, "w", encoding="utf-8") as f:
        json.dump(output, f, indent=2, ensure_ascii=False)
    print(f"\nResults saved: {json_path}")

    # Also save a readable markdown summary
    md_path = RESULT_DIR / "imbalance_summary.md"
    with open(md_path, "w", encoding="utf-8") as f:
        f.write("# CNN-1D 类别不平衡实验\n\n")
        f.write(f"## 实验配置\n")
        f.write(f"- Epochs: {EPOCHS} | Batch: {BATCH} | LR: {LR} | Seed: {SEED}\n")
        f.write(f"- Device: {DEVICE} | Input dim: {INPUT_DIM}\n\n")

        f.write("## 原始数据分布\n\n")
        f.write("| 类别 | 训练集 |\n|---|---|\n")
        for i, name in enumerate(CLASS_NAMES):
            f.write(f"| {name} | {(y_train_raw == i).sum():,} |\n")

        f.write("\n## 各策略训练集分布\n\n")
        f.write("| 策略 | Normal | DoS | DDoS | Bot | Web Attack | 总样本 |\n")
        f.write("|---|---|---|---|---|---|---|\n")
        for r in all_results:
            dist = r["train_distribution"]
            f.write(f"| {r['strategy']} | {dist['Normal']:,} | {dist['DoS']:,} | "
                    f"{dist['DDoS']:,} | {dist['Bot']:,} | {dist['Web Attack']:,} | "
                    f"{r['train_samples']:,} |\n")

        f.write("\n## 测试集结果\n\n")
        f.write("| 策略 | Acc | F1_macro | F1_w | AUC | Normal | DoS | DDoS | Bot | WebAtk |\n")
        f.write("|---|---|---|---|---|---|---|---|---|---|\n")
        for r in all_results:
            m = r["test_metrics"]
            pc = m["per_class"]
            f.write(f"| {r['strategy']} | {m['Accuracy']:.4f} | {m['F1_macro']:.4f} | "
                    f"{m['F1_weighted']:.4f} | {m['AUC_ovr']:.4f} | "
                    f"{pc['Normal']['F1']:.4f} | {pc['DoS']['F1']:.4f} | "
                    f"{pc['DDoS']['F1']:.4f} | {pc['Bot']['F1']:.4f} | "
                    f"{pc['Web Attack']['F1']:.4f} |\n")

        f.write("\n## 少数类改善幅度\n\n")
        f.write("| 策略 | Bot F1 | vs Baseline | WebAtk F1 | vs Baseline |\n")
        f.write("|---|---|---|---|---|\n")
        base_bot = all_results[0]["test_metrics"]["per_class"]["Bot"]["F1"]
        base_web = all_results[0]["test_metrics"]["per_class"]["Web Attack"]["F1"]
        for r in all_results:
            pc = r["test_metrics"]["per_class"]
            b_f1 = pc["Bot"]["F1"]
            w_f1 = pc["Web Attack"]["F1"]
            b_delta = b_f1 - base_bot
            w_delta = w_f1 - base_web
            f.write(f"| {r['strategy']} | {b_f1:.4f} | {b_delta:+.4f} | "
                    f"{w_f1:.4f} | {w_delta:+.4f} |\n")

    print(f"Markdown saved: {md_path}")
    print("\nDone!")

if __name__ == "__main__":
    main()
