"""Data augmentation experiments: Gaussian Noise (basic) + Mixup (advanced) for 3 models."""
import json, time, warnings, copy
from pathlib import Path
import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset

warnings.filterwarnings("ignore")

BASE = Path(r"D:\Claude  deepseek")
DATA_DIR = BASE / "实验生成数据" / "multiclass"
RESULT_DIR = BASE / "训练结果"

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
SEED, EPOCHS, BATCH, LR = 42, 80, 256, 1e-3
INPUT_DIM, NUM_CLASSES = 77, 5

torch.manual_seed(SEED); np.random.seed(SEED)
print(f"Device: {DEVICE}")

# ── Data ──────────────────────────────────────────────────────────
train = np.load(DATA_DIR / "train.npz"); val = np.load(DATA_DIR / "val.npz")
X_train = np.nan_to_num(train["X"], nan=0.0); y_train = train["y"]
X_val = np.nan_to_num(val["X"], nan=0.0); y_val = val["y"]

train_ds = TensorDataset(torch.tensor(X_train, dtype=torch.float32), torch.tensor(y_train, dtype=torch.long))
val_ds = TensorDataset(torch.tensor(X_val, dtype=torch.float32), torch.tensor(y_val, dtype=torch.long))
train_loader = DataLoader(train_ds, batch_size=BATCH, shuffle=True)
val_loader = DataLoader(val_ds, batch_size=BATCH)

X_train_normal = X_train[y_train == 0]
normal_ds = TensorDataset(torch.tensor(X_train_normal, dtype=torch.float32))
normal_loader = DataLoader(normal_ds, batch_size=BATCH, shuffle=True)
criterion = nn.CrossEntropyLoss()

# ── Augmentation functions ────────────────────────────────────────
def gaussian_noise(X, sigma=0.03):
    """Add Gaussian noise to features, clipped to keep values reasonable."""
    noise = torch.randn_like(X) * sigma
    return torch.clamp(X + noise, -5.0, 5.0)

def mixup_data(X, y, alpha=0.2):
    """Mixup: blend random pairs of samples. λ ~ Beta(α, α)."""
    if alpha > 0:
        lam = np.random.beta(alpha, alpha)
    else:
        lam = 1.0
    batch_size = X.size(0)
    index = torch.randperm(batch_size, device=X.device)
    mixed_X = lam * X + (1 - lam) * X[index]
    y_a, y_b = y, y[index]
    return mixed_X, y_a, y_b, lam

def mixup_criterion(criterion, pred, y_a, y_b, lam):
    """Mixup loss: weighted sum of two cross-entropy losses."""
    return lam * criterion(pred, y_a) + (1 - lam) * criterion(pred, y_b)

# ── Model builders ────────────────────────────────────────────────
def build_cnn1d():
    class Model(nn.Module):
        def __init__(self):
            super().__init__()
            self.conv = nn.Sequential(
                nn.Conv1d(1, 16, 3, padding=1), nn.BatchNorm1d(16), nn.ReLU(),
                nn.Conv1d(16, 32, 3, padding=1), nn.BatchNorm1d(32), nn.ReLU(),
                nn.Conv1d(32, 64, 3, padding=1), nn.BatchNorm1d(64), nn.ReLU(),
            )
            self.pool = nn.AdaptiveAvgPool1d(1)
            self.classifier = nn.Sequential(
                nn.Linear(64, 64), nn.ReLU(), nn.Dropout(0.3), nn.Linear(64, NUM_CLASSES))
        def forward(self, x):
            if x.dim() == 2: x = x.unsqueeze(1)
            x = self.conv(x); x = self.pool(x).squeeze(-1)
            return self.classifier(x)
        def count_params(self):
            return sum(p.numel() for p in self.parameters() if p.requires_grad)
    return Model()

def build_ae_classifier():
    class Model(nn.Module):
        def __init__(self):
            super().__init__()
            self.ae = nn.Sequential(
                nn.Linear(INPUT_DIM, 64), nn.ReLU(), nn.Linear(64, 16),
                nn.Linear(16, 64), nn.ReLU(), nn.Linear(64, INPUT_DIM))
            self.classifier = nn.Sequential(
                nn.Linear(16, 64), nn.ReLU(), nn.Dropout(0.3), nn.Linear(64, NUM_CLASSES))
        def forward(self, x): return self.classifier(self.ae[:3](x))
        def count_params(self):
            return sum(p.numel() for p in self.parameters() if p.requires_grad)
    return Model()

def build_lstm():
    class Model(nn.Module):
        def __init__(self):
            super().__init__()
            self.lstm = nn.LSTM(INPUT_DIM, 128, 2, batch_first=True, dropout=0.3, bidirectional=True)
            self.classifier = nn.Sequential(
                nn.Linear(256, 128), nn.ReLU(), nn.Dropout(0.3), nn.Linear(128, NUM_CLASSES))
        def forward(self, x):
            if x.dim() == 2: x = x.unsqueeze(1)
            out, (h_n, _) = self.lstm(x)
            last = torch.cat([h_n[-2], h_n[-1]], dim=-1)
            return self.classifier(last)
        def count_params(self):
            return sum(p.numel() for p in self.parameters() if p.requires_grad)
    return Model()

MODEL_BUILDERS = {"CNN-1D": build_cnn1d, "AE+Classifier": build_ae_classifier, "LSTM": build_lstm}

# ── Training ──────────────────────────────────────────────────────
@torch.no_grad()
def compute_loss_acc(model, loader):
    model.eval(); total_loss, correct, total = 0.0, 0, 0
    for X, y in loader:
        X, y = X.to(DEVICE), y.to(DEVICE)
        logits = model(X); loss = criterion(logits, y)
        total_loss += loss.item() * X.size(0)
        correct += (logits.argmax(1) == y).sum().item(); total += X.size(0)
    model.train()
    return total_loss / total, correct / total

def train_standard(model, name, epochs=EPOCHS):
    """Standard training (no augmentation) — used for CNN-1D and LSTM."""
    model.to(DEVICE); model.train()
    opt = torch.optim.Adam(model.parameters(), lr=LR)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, epochs)
    t0 = time.time()
    for epoch in range(1, epochs + 1):
        for X, y in train_loader:
            X, y = X.to(DEVICE), y.to(DEVICE)
            opt.zero_grad(); loss = criterion(model(X), y); loss.backward(); opt.step()
        sched.step()
    val_loss, val_acc = compute_loss_acc(model, val_loader)
    elapsed = time.time() - t0
    print(f"    {name}: val_loss={val_loss:.4f} val_acc={val_acc:.4f} ({elapsed:.0f}s)")
    return {"val_loss": round(val_loss, 6), "val_acc": round(val_acc, 4), "time_s": round(elapsed, 1)}

def train_with_gaussian(model, name, sigma=0.03, epochs=EPOCHS):
    """Training with Gaussian noise augmentation."""
    model.to(DEVICE); model.train()
    opt = torch.optim.Adam(model.parameters(), lr=LR)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, epochs)
    t0 = time.time()
    for epoch in range(1, epochs + 1):
        for X, y in train_loader:
            X = gaussian_noise(X.to(DEVICE), sigma); y = y.to(DEVICE)
            opt.zero_grad(); loss = criterion(model(X), y); loss.backward(); opt.step()
        sched.step()
    val_loss, val_acc = compute_loss_acc(model, val_loader)
    elapsed = time.time() - t0
    print(f"    {name}: val_loss={val_loss:.4f} val_acc={val_acc:.4f} ({elapsed:.0f}s)")
    return {"val_loss": round(val_loss, 6), "val_acc": round(val_acc, 4), "time_s": round(elapsed, 1)}

def train_with_mixup(model, name, alpha=0.2, epochs=EPOCHS):
    """Training with Mixup augmentation."""
    model.to(DEVICE); model.train()
    opt = torch.optim.Adam(model.parameters(), lr=LR)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, epochs)
    t0 = time.time()
    for epoch in range(1, epochs + 1):
        for X, y in train_loader:
            X, y = X.to(DEVICE), y.to(DEVICE)
            X_mix, y_a, y_b, lam = mixup_data(X, y, alpha)
            opt.zero_grad()
            loss = mixup_criterion(criterion, model(X_mix), y_a, y_b, lam)
            loss.backward(); opt.step()
        sched.step()
    val_loss, val_acc = compute_loss_acc(model, val_loader)
    elapsed = time.time() - t0
    print(f"    {name}: val_loss={val_loss:.4f} val_acc={val_acc:.4f} ({elapsed:.0f}s)")
    return {"val_loss": round(val_loss, 6), "val_acc": round(val_acc, 4), "time_s": round(elapsed, 1)}

def train_ae_classifier_with_aug(model, name, aug_type, pretrain_epochs=50, epochs=EPOCHS):
    """AE+Classifier two-stage training with augmentation applied in finetuning."""
    enc = model.ae[:3]
    dec = model.ae[3:]

    # Phase 1: AE pretrain (no augmentation — reconstruction is self-supervised)
    ae_full = nn.Sequential(enc, dec).to(DEVICE)
    opt = torch.optim.Adam(ae_full.parameters(), lr=LR)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, pretrain_epochs)
    mse = nn.MSELoss()
    for epoch in range(1, pretrain_epochs + 1):
        for (X,) in normal_loader:
            X = X.to(DEVICE); opt.zero_grad()
            loss = mse(ae_full(X), X); loss.backward(); opt.step()
        sched.step()

    # Phase 2: finetune with augmentation
    model.to(DEVICE)
    enc_lr = LR if aug_type == "mixup" else LR * 0.1  # Mixup needs full-LR encoder to adapt
    opt = torch.optim.Adam([
        {"params": enc.parameters(), "lr": enc_lr},
        {"params": model.classifier.parameters(), "lr": LR},
    ])
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, epochs)
    t0 = time.time()

    for epoch in range(1, epochs + 1):
        for X, y in train_loader:
            X, y = X.to(DEVICE), y.to(DEVICE)
            if aug_type == "gaussian":
                X = gaussian_noise(X, 0.03)
                opt.zero_grad(); loss = criterion(model(X), y); loss.backward()
            elif aug_type == "mixup":
                X, y_a, y_b, lam = mixup_data(X, y, 0.2)
                opt.zero_grad()
                loss = mixup_criterion(criterion, model(X), y_a, y_b, lam)
            else:
                opt.zero_grad(); loss = criterion(model(X), y); loss.backward()
            opt.step()
        sched.step()

    val_loss, val_acc = compute_loss_acc(model, val_loader)
    elapsed = time.time() - t0
    print(f"    {name}: val_loss={val_loss:.4f} val_acc={val_acc:.4f} ({elapsed:.0f}s)")
    return {"val_loss": round(val_loss, 6), "val_acc": round(val_acc, 4), "time_s": round(elapsed, 1)}

# ── Experiment definitions ────────────────────────────────────────
experiments = [
    # CNN-1D
    {"model": "CNN-1D", "aug": "Gaussian Noise", "desc": "高斯噪声 σ=0.03"},
    {"model": "CNN-1D", "aug": "Mixup", "desc": "Mixup α=0.2"},
    # AE+Classifier
    {"model": "AE+Classifier", "aug": "Gaussian Noise", "desc": "高斯噪声 σ=0.03"},
    {"model": "AE+Classifier", "aug": "Mixup", "desc": "Mixup α=0.2"},
    # LSTM
    {"model": "LSTM", "aug": "Gaussian Noise", "desc": "高斯噪声 σ=0.03"},
    {"model": "LSTM", "aug": "Mixup", "desc": "Mixup α=0.2"},
]

print(f"\n{'='*60}")
print(f"  数据增强实验: {len(experiments)} 组")
print(f"{'='*60}")

results = []
for i, exp in enumerate(experiments):
    model_name = exp["model"]
    aug = exp["aug"]
    exp_name = f"{model_name} + {aug}"
    print(f"\n[{i+1}/{len(experiments)}] {exp_name} ({exp['desc']})")

    model = MODEL_BUILDERS[model_name]()
    result = {"model": model_name, "augmentation": aug, "desc": exp["desc"]}

    try:
        if model_name == "AE+Classifier":
            r = train_ae_classifier_with_aug(model, exp_name,
                "gaussian" if "Gaussian" in aug else "mixup")
        elif "Gaussian" in aug:
            r = train_with_gaussian(model, exp_name)
        else:
            r = train_with_mixup(model, exp_name)
        result.update(r)
    except Exception as e:
        print(f"    ERROR: {e}")
        result["error"] = str(e)

    results.append(result)
    with open(RESULT_DIR / "augmentation_results.json", "w", encoding="utf-8") as f:
        json.dump(results, f, indent=2, ensure_ascii=False)

print(f"\nDone. {len([r for r in results if 'error' not in r])}/{len(results)} succeeded.")
print(f"Results: {RESULT_DIR / 'augmentation_results.json'}")
