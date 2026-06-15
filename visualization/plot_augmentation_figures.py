"""数据增强对比柱状图 — Gaussian Noise & Mixup vs Baseline."""
import json
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

BASE = Path(r"D:\Claude  deepseek")
AUG_PATH = BASE / "训练结果" / "augmentation_results.json"
ABL_PATH = BASE / "训练结果" / "ablation_sensitivity_results.json"
OUT_DIR = BASE / "图表生成"

# ── Nature style ──────────────────────────────────────────────────
plt.rcParams.update({
    "font.family": "sans-serif",
    "font.sans-serif": ["Microsoft YaHei", "SimHei", "Arial", "DejaVu Sans"],
    "axes.unicode_minus": False,
    "font.size": 8.5, "axes.titlesize": 10, "axes.labelsize": 9,
    "xtick.labelsize": 8, "ytick.labelsize": 7.5, "legend.fontsize": 8,
    "figure.dpi": 300, "savefig.dpi": 300, "savefig.bbox": "tight",
    "savefig.pad_inches": 0.04, "axes.linewidth": 0.5,
    "legend.frameon": True, "legend.framealpha": 0.9,
    "legend.edgecolor": "#cccccc", "legend.fancybox": False,
    "legend.borderpad": 0.25, "legend.labelspacing": 0.12,
    "legend.handlelength": 1.0, "legend.handletextpad": 0.4,
})

MODEL_LABELS = ["CNN-1D", "AE + 分类头", "LSTM"]
MODELS_KEY  = ["CNN-1D", "AE+Classifier", "LSTM"]
COLORS = {"CNN-1D": "#2878B5", "AE+Classifier": "#54B345", "LSTM": "#E89230"}

with open(AUG_PATH, "r", encoding="utf-8") as f:
    aug_results = json.load(f)
with open(ABL_PATH, "r", encoding="utf-8") as f:
    abl_results = json.load(f)

# Baseline val_acc
baselines = {}
for r in abl_results:
    if r["type"] == "baseline" and "error" not in r:
        baselines[r["model"]] = r["val_acc"]

# Augmentation results
aug_by_model = {}
for r in aug_results:
    if "error" not in r:
        m = r["model"]
        if m not in aug_by_model:
            aug_by_model[m] = {}
        aug_by_model[m][r["augmentation"]] = r["val_acc"]

# ===================================================================
# 图1: 高斯噪声增强对比
# ===================================================================
fig, ax = plt.subplots(figsize=(5.8, 4.2))

x = np.arange(len(MODEL_LABELS))
width = 0.28

for i, model in enumerate(MODELS_KEY):
    bl = baselines.get(model, 0)
    gn = aug_by_model.get(model, {}).get("Gaussian Noise", 0)

    # Baseline bar
    b1 = ax.bar(x[i] - width/2, bl, width, color=COLORS[model], alpha=0.35,
                edgecolor="white", linewidth=0.4, zorder=2, label="原始训练" if i == 0 else "")
    # Gaussian bar
    b2 = ax.bar(x[i] + width/2, gn, width, color=COLORS[model], alpha=0.85,
                edgecolor="white", linewidth=0.4, zorder=2, label="高斯噪声增强" if i == 0 else "")

    # Labels
    ax.text(x[i] - width/2, bl + 0.005, f"{bl:.2%}", ha="center", fontsize=7, fontweight="bold", color="#888888")
    ax.text(x[i] + width/2, gn + 0.005, f"{gn:.2%}", ha="center", fontsize=7, fontweight="bold", color="#1A1A2E")

    # Delta
    delta = gn - bl
    color = "#D55E00" if delta > 0 else "#888888"
    sign = "+" if delta > 0 else ""
    ax.text(x[i], max(bl, gn) + 0.018, f"{sign}{delta:.2%}", ha="center", fontsize=6.5, color=color, fontweight="bold")

ax.set_xticks(x)
ax.set_xticklabels(MODEL_LABELS, fontsize=8.5)
ax.set_ylabel("验证集准确率")
ax.set_ylim(0.88, 1.02)
ax.legend(loc="lower right", ncol=1)
ax.grid(True, alpha=0.10, linewidth=0.3, axis="y")
ax.spines["top"].set_visible(False)
ax.spines["right"].set_visible(False)
ax.set_title("高斯噪声增强对比（σ=0.03）\nCIC-IDS-2017 五分类验证集", fontweight="bold", pad=8, linespacing=1.3)

fig.tight_layout(pad=0.6)
fig.savefig(OUT_DIR / "aug_gaussian.png", dpi=300)
fig.savefig(OUT_DIR / "aug_gaussian.pdf", dpi=300)
plt.close()
print("Saved: aug_gaussian.png / aug_gaussian.pdf")

# ===================================================================
# 图2: Mixup 增强对比
# ===================================================================
fig, ax = plt.subplots(figsize=(5.8, 4.2))

for i, model in enumerate(MODELS_KEY):
    bl = baselines.get(model, 0)
    mx = aug_by_model.get(model, {}).get("Mixup", 0)

    b1 = ax.bar(x[i] - width/2, bl, width, color=COLORS[model], alpha=0.35,
                edgecolor="white", linewidth=0.4, zorder=2, label="原始训练" if i == 0 else "")
    b2 = ax.bar(x[i] + width/2, mx, width, color=COLORS[model], alpha=0.85,
                edgecolor="white", linewidth=0.4, zorder=2, label="Mixup 增强" if i == 0 else "")

    ax.text(x[i] - width/2, bl + 0.005, f"{bl:.2%}", ha="center", fontsize=7, fontweight="bold", color="#888888")
    ax.text(x[i] + width/2, mx + 0.005, f"{mx:.2%}", ha="center", fontsize=7, fontweight="bold", color="#1A1A2E")

    delta = mx - bl
    color = "#D55E00" if delta > 0 else "#2878B5" if delta < 0 else "#888888"
    sign = "+" if delta > 0 else ""
    ax.text(x[i], max(bl, mx) + 0.018, f"{sign}{delta:.2%}", ha="center", fontsize=6.5, color=color, fontweight="bold")

ax.set_xticks(x)
ax.set_xticklabels(MODEL_LABELS, fontsize=8.5)
ax.set_ylabel("验证集准确率")
ax.set_ylim(0.88, 1.02)
ax.legend(loc="lower left", ncol=1)
ax.grid(True, alpha=0.10, linewidth=0.3, axis="y")
ax.spines["top"].set_visible(False)
ax.spines["right"].set_visible(False)
ax.set_title("Mixup 增强对比（α=0.2）\nCIC-IDS-2017 五分类验证集", fontweight="bold", pad=8, linespacing=1.3)

fig.tight_layout(pad=0.6)
fig.savefig(OUT_DIR / "aug_mixup.png", dpi=300)
fig.savefig(OUT_DIR / "aug_mixup.pdf", dpi=300)
plt.close()
print("Saved: aug_mixup.png / aug_mixup.pdf")

print("\n完成。")
