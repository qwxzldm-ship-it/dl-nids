"""Nature-style t-SNE visualization — CIC-IDS-2017 5-class features."""
import numpy as np
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import NullFormatter
from sklearn.manifold import TSNE

BASE = Path(r"D:\Claude  deepseek")
DATA_DIR = BASE / "实验生成数据" / "multiclass"
OUT_DIR = BASE / "图表生成"
EMBED_PATH = OUT_DIR / "tsne_embedding.npz"

CLASS_NAMES = ["Normal", "DoS", "DDoS", "Bot", "Web Attack"]

# Colourblind-safe Nature palette (Wong, 2011)
COLORS = ["#0072B2", "#D55E00", "#009E73", "#CC79A7", "#F0E442"]
# Reorder for better contrast against white: darker first
COLORS = ["#0072B2", "#D55E00", "#009E73", "#CC79A7", "#999933"]

PER_CLASS = 1200
SEED = 42

# ── Global style ──────────────────────────────────────────────────
plt.rcParams.update({
    "font.family": "sans-serif",
    "font.sans-serif": ["Arial", "Helvetica", "DejaVu Sans"],
    "font.size": 8,
    "axes.titlesize": 9,
    "axes.labelsize": 8,
    "xtick.labelsize": 6.5,
    "ytick.labelsize": 6.5,
    "legend.fontsize": 7,
    "figure.dpi": 300,
    "savefig.dpi": 300,
    "savefig.bbox": "tight",
    "savefig.pad_inches": 0.04,
    "axes.linewidth": 0.5,
    "legend.frameon": True,
    "legend.framealpha": 0.85,
    "legend.edgecolor": "#cccccc",
    "legend.fancybox": False,
    "legend.borderpad": 0.3,
    "legend.labelspacing": 0.15,
    "legend.handlelength": 1.0,
    "legend.handletextpad": 0.5,
})

# ── Load data ─────────────────────────────────────────────────────
print("Loading data...")
train = np.load(DATA_DIR / "train.npz", allow_pickle=True)
test = np.load(DATA_DIR / "test.npz", allow_pickle=True)
X = np.concatenate([train["X"], test["X"]], axis=0)
y = np.concatenate([train["y"], test["y"]], axis=0)
X = np.nan_to_num(X, nan=0.0, posinf=0.0, neginf=0.0)

# Equal per-class sampling
samples = []
for cls in range(5):
    idx = np.where(y == cls)[0]
    n = min(PER_CLASS, len(idx))
    chosen = np.random.RandomState(SEED).choice(idx, size=n, replace=False)
    samples.append(X[chosen])
    print(f"  {CLASS_NAMES[cls]}: {n}/{len(idx)}")

X_sub = np.concatenate(samples, axis=0)
y_sub = np.concatenate([np.full(len(s), i) for i, s in enumerate(samples)])

# ── t-SNE ─────────────────────────────────────────────────────────
if EMBED_PATH.exists():
    print("Loading cached t-SNE embedding...")
    emb = np.load(EMBED_PATH)
    X_2d = emb["X"]
else:
    print(f"Running t-SNE on {X_sub.shape[0]} samples...")
    tsne = TSNE(n_components=2, random_state=SEED, perplexity=30,
                max_iter=1200, verbose=1)
    X_2d = tsne.fit_transform(X_sub)
    np.savez_compressed(EMBED_PATH, X=X_2d, y=y_sub)
    print(f"Embedding saved: {EMBED_PATH}")

# ── Plot ──────────────────────────────────────────────────────────
fig, ax = plt.subplots(figsize=(5.5, 5.0))

# Plot smaller classes last (on top) for visibility
order = [0, 1, 2, 4, 3]  # Bot (smallest) on top

for cls in order:
    mask = y_sub == cls
    ax.scatter(
        X_2d[mask, 0], X_2d[mask, 1],
        c=COLORS[cls], label=CLASS_NAMES[cls],
        alpha=0.45, s=4, edgecolors="none", rasterized=True,
    )

# Despine
ax.spines["top"].set_visible(False)
ax.spines["right"].set_visible(False)

# Clean ticks
ax.xaxis.set_major_formatter(NullFormatter())
ax.yaxis.set_major_formatter(NullFormatter())
ax.tick_params(length=0)

ax.set_xlabel("t-SNE 1")
ax.set_ylabel("t-SNE 2")

# Legend with larger markers for readability
leg = ax.legend(loc="upper right", markerscale=2.5, ncol=1,
                title="Class", title_fontsize=7.5)
leg.get_frame().set_linewidth(0.3)

fig.tight_layout(pad=0.5)

# Outputs
png_path = OUT_DIR / "tsne_5class_nature.png"
pdf_path = OUT_DIR / "tsne_5class_nature.pdf"
fig.savefig(png_path, dpi=300)
fig.savefig(pdf_path, dpi=300)
plt.close(fig)

print(f"Saved: {png_path}")
print(f"Saved: {pdf_path}")
