"""Evaluate 3 models on test set & draw Nature-style confusion matrices."""
import json, warnings
from pathlib import Path
import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset
from sklearn.metrics import confusion_matrix, classification_report

warnings.filterwarnings("ignore")

BASE = Path(r"D:\Claude  deepseek")
DATA_DIR = BASE / "实验生成数据" / "multiclass"
MODEL_DIR = BASE / "web_scan_waf" / "models"
OUT_DIR = BASE / "图表生成"
RESULT_DIR = BASE / "训练结果"

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
INPUT_DIM = 77
NUM_CLASSES = 5
CLASS_NAMES = ["Normal", "DoS", "DDoS", "Bot", "Web Attack"]
BATCH = 256

# ── Model definitions (must match training) ───────────────────────
class CNN1D(nn.Module):
    def __init__(self, input_dim=77, num_classes=5, hidden=64):
        super().__init__()
        self.conv = nn.Sequential(
            nn.Conv1d(1, 16, 3, padding=1), nn.BatchNorm1d(16), nn.ReLU(),
            nn.Conv1d(16, 32, 3, padding=1), nn.BatchNorm1d(32), nn.ReLU(),
            nn.Conv1d(32, 64, 3, padding=1), nn.BatchNorm1d(64), nn.ReLU(),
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

class AEEncoder(nn.Module):
    def __init__(self, input_dim=77, hidden=64, bottleneck=16):
        super().__init__()
        self.encoder = nn.Sequential(
            nn.Linear(input_dim, hidden), nn.ReLU(),
            nn.Linear(hidden, bottleneck),
        )
        self.decoder = nn.Sequential(
            nn.Linear(bottleneck, hidden), nn.ReLU(),
            nn.Linear(hidden, input_dim),
        )

    def forward(self, x):
        return self.decoder(self.encoder(x))

    def encode(self, x):
        return self.encoder(x)

class AEClassifier(nn.Module):
    def __init__(self, input_dim=77, hidden=64, bottleneck=16, num_classes=5):
        super().__init__()
        self.ae = AEEncoder(input_dim, hidden, bottleneck)
        self.classifier = nn.Sequential(
            nn.Linear(bottleneck, hidden), nn.ReLU(), nn.Dropout(0.3),
            nn.Linear(hidden, num_classes),
        )

    def forward(self, x):
        return self.classifier(self.ae.encode(x))

class LSTMClassifier(nn.Module):
    def __init__(self, input_dim=77, hidden_dim=128, num_layers=2, num_classes=5):
        super().__init__()
        self.lstm = nn.LSTM(input_dim, hidden_dim, num_layers, batch_first=True,
                            dropout=0.3, bidirectional=True)
        lstm_out = hidden_dim * 2
        self.classifier = nn.Sequential(
            nn.Linear(lstm_out, hidden_dim), nn.ReLU(), nn.Dropout(0.3),
            nn.Linear(hidden_dim, num_classes),
        )

    def forward(self, x):
        if x.dim() == 2:
            x = x.unsqueeze(1)
        out, (h_n, _) = self.lstm(x)
        last = torch.cat([h_n[-2], h_n[-1]], dim=-1)
        return self.classifier(last)

# ── Load data ─────────────────────────────────────────────────────
print("Loading test data...")
test = np.load(DATA_DIR / "test.npz")
X_test = np.nan_to_num(test["X"], nan=0.0)
y_test = test["y"]

test_ds = TensorDataset(torch.tensor(X_test, dtype=torch.float32),
                        torch.tensor(y_test, dtype=torch.long))
test_loader = DataLoader(test_ds, batch_size=BATCH)

# ── Evaluate ──────────────────────────────────────────────────────
def evaluate(model, name):
    model.to(DEVICE)
    model.eval()
    all_preds, all_labels = [], []

    with torch.no_grad():
        for X, y in test_loader:
            X, y = X.to(DEVICE), y.to(DEVICE)
            logits = model(X)
            preds = logits.argmax(1)
            all_preds.append(preds.cpu().numpy())
            all_labels.append(y.cpu().numpy())

    y_pred = np.concatenate(all_preds)
    y_true = np.concatenate(all_labels)

    acc = (y_pred == y_true).mean()
    cm = confusion_matrix(y_true, y_pred)

    # Per-class metrics
    report = classification_report(y_true, y_pred, target_names=CLASS_NAMES,
                                   output_dict=True, zero_division=0)

    print(f"\n{'='*60}")
    print(f"  {name}  |  Test Accuracy: {acc:.4f}")
    print(f"{'='*60}")
    for cls_name in CLASS_NAMES:
        r = report[cls_name]
        print(f"  {cls_name:12s}  P={r['precision']:.4f}  R={r['recall']:.4f}  F1={r['f1-score']:.4f}  support={int(r['support'])}")

    return {"name": name, "accuracy": acc, "cm": cm.tolist(),
            "report": report, "y_pred": y_pred.tolist(), "y_true": y_true.tolist()}


# Load and evaluate all 3 models
models = {
    "CNN-1D":        (CNN1D(INPUT_DIM, NUM_CLASSES), MODEL_DIR / "cnn1d.pt"),
    "AE+Classifier": (AEClassifier(INPUT_DIM),        MODEL_DIR / "ae_classifier.pt"),
    "LSTM":          (LSTMClassifier(INPUT_DIM),       MODEL_DIR / "lstm.pt"),
}

results = {}
for name, (model, path) in models.items():
    print(f"\nLoading {name} from {path}...")
    state = torch.load(path, map_location=DEVICE, weights_only=True)
    if "weights" in state:
        model.load_state_dict(state["weights"])
    elif "model_state_dict" in state:
        model.load_state_dict(state["model_state_dict"])
    else:
        model.load_state_dict(state)
    results[name] = evaluate(model, name)

# Save results
json_path = RESULT_DIR / "test_results.json"
with open(json_path, "w", encoding="utf-8") as f:
    json.dump(results, f, indent=2, ensure_ascii=False)
print(f"\nResults saved: {json_path}")

# ── Nature-style confusion matrix plot ────────────────────────────
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import NullFormatter

plt.rcParams.update({
    "font.family": "sans-serif",
    "font.sans-serif": ["Arial", "Helvetica", "DejaVu Sans"],
    "font.size": 11,
    "axes.titlesize": 12.5,
    "axes.labelsize": 11,
    "xtick.labelsize": 10,
    "ytick.labelsize": 10,
    "figure.dpi": 300,
    "savefig.dpi": 300,
    "savefig.bbox": "tight",
    "savefig.pad_inches": 0.06,
})

MODEL_LABELS = {"CNN-1D": "CNN-1D", "AE+Classifier": "AE + Classifier", "LSTM": "LSTM"}
SHORT_NAMES = ["Nor.", "DoS", "DDoS", "Bot", "Web"]

fig, axes = plt.subplots(1, 3, figsize=(18, 5.5))
fig.subplots_adjust(right=0.91, wspace=0.35)

for ax, (name, res) in zip(axes, results.items()):
    cm = np.array(res["cm"])
    cm_norm = cm.astype("float") / cm.sum(axis=1, keepdims=True)

    # Show normalized values
    im = ax.imshow(cm_norm, cmap="Blues", vmin=0, vmax=1, aspect="auto")

    # Annotate each cell with count + percentage
    for i in range(5):
        for j in range(5):
            count = cm[i, j]
            pct = cm_norm[i, j]
            if pct > 0.6:
                color = "white"
            else:
                color = "#1A1A2E"
            text = f"{count}\n({pct:.1%})" if pct >= 0.005 else f"{count}\n(<0.5%)" if count > 0 else "0"
            ax.text(j, i, text, ha="center", va="center", fontsize=8.0,
                    color=color, fontweight="bold" if pct > 0.6 else "normal")

    ax.set_xticks(range(5))
    ax.set_xticklabels(SHORT_NAMES, fontsize=9)
    ax.set_yticks(range(5))
    ax.set_yticklabels(SHORT_NAMES, fontsize=9)

    # Axis labels only on edges
    if name == "CNN-1D":
        ax.set_ylabel("True Class", fontsize=11)
    ax.set_xlabel("Predicted Class", fontsize=11)

    # Title with accuracy
    ax.set_title(f"{MODEL_LABELS[name]}\nAcc = {res['accuracy']:.2%}",
                 fontsize=13, fontweight="bold", pad=8, linespacing=1.3)

    # Clean spines
    for spine in ax.spines.values():
        spine.set_visible(False)
    ax.tick_params(length=0)

# Colorbar (reserved space on the right, won't overlap subplots)
cbar_ax = fig.add_axes([0.93, 0.18, 0.012, 0.64])
cbar = fig.colorbar(im, cax=cbar_ax)
cbar.ax.tick_params(labelsize=9)
cbar.set_label("Recall", fontsize=10)

# Panel labels
for ax, lbl in zip(axes, "abc"):
    ax.text(-0.1, 1.08, lbl, transform=ax.transAxes, fontsize=10,
            fontweight="bold", va="bottom", ha="left")

fig.suptitle("Confusion Matrices on Test Set  —  CIC-IDS-2017  5-Class",
             fontsize=14, fontweight="bold", y=1.04)

cm_png = OUT_DIR / "confusion_matrices.png"
cm_pdf = OUT_DIR / "confusion_matrices.pdf"
fig.savefig(cm_png, dpi=300)
fig.savefig(cm_pdf, dpi=300)
plt.close(fig)

print(f"Saved: {cm_png}")
print(f"Saved: {cm_pdf}")
print("\nDone.")
