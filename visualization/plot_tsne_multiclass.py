"""t-SNE 降维可视化：5 类流量特征分布"""
import numpy as np
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.font_manager as fm
from sklearn.manifold import TSNE

# 设置中文字体
for fpath in fm.findSystemFonts():
    if "simhei" in fpath.lower() or "simsun" in fpath.lower() or "msyh" in fpath.lower():
        plt.rcParams["font.sans-serif"] = [fm.FontProperties(fname=fpath).get_name()]
        break
else:
    plt.rcParams["font.sans-serif"] = ["SimHei", "Microsoft YaHei", "DejaVu Sans"]
plt.rcParams["axes.unicode_minus"] = False

BASE = Path(r"D:\Claude  deepseek")
DATA_DIR = BASE / "实验生成数据" / "multiclass"
OUTPUT_DIR = BASE / "图表生成"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

CLASS_NAMES = ["Normal", "DoS", "DDoS", "Bot", "Web Attack"]
COLORS = ["#2E86AB", "#A23B72", "#F18F01", "#C73E1D", "#3B1F2B"]

# 每类取样数量（太多 t-SNE 太慢）
PER_CLASS = 1200
SEED = 42

print("加载数据...")
train = np.load(DATA_DIR / "train.npz", allow_pickle=True)
X_train, y_train = train["X"], train["y"]
test = np.load(DATA_DIR / "test.npz", allow_pickle=True)
X_test, y_test = test["X"], test["y"]

# 合并训练+测试（标准化后的数据）
X = np.concatenate([X_train, X_test], axis=0)
y = np.concatenate([y_train, y_test], axis=0)
# 去除残留 NaN/Inf
X = np.nan_to_num(X, nan=0.0, posinf=0.0, neginf=0.0)

# 等量取样
samples = []
for cls in range(5):
    idx = np.where(y == cls)[0]
    n = min(PER_CLASS, len(idx))
    chosen = np.random.RandomState(SEED).choice(idx, size=n, replace=False)
    samples.append(X[chosen])
    print(f"  {CLASS_NAMES[cls]}: 取 {n}/{len(idx)} 条")

X_sub = np.concatenate(samples, axis=0)
y_sub = np.concatenate([np.full(len(s), i) for i, s in enumerate(samples)])

print(f"\nt-SNE 降维中... ({X_sub.shape[0]} 条 × {X_sub.shape[1]} 维)")
tsne = TSNE(n_components=2, random_state=SEED, perplexity=30, max_iter=1000, verbose=1)
X_2d = tsne.fit_transform(X_sub)

# 画图
fig, ax = plt.subplots(figsize=(10, 8))
for cls in range(5):
    mask = y_sub == cls
    ax.scatter(
        X_2d[mask, 0], X_2d[mask, 1],
        c=COLORS[cls], label=CLASS_NAMES[cls],
        alpha=0.5, s=8, edgecolors="none"
    )

ax.set_title("t-SNE 特征降维可视化（CIC-IDS-2017 五类流量）", fontsize=14)
ax.set_xlabel("t-SNE Dimension 1")
ax.set_ylabel("t-SNE Dimension 2")
ax.legend(markerscale=4, fontsize=11)
fig.tight_layout()

outpath = OUTPUT_DIR / "tsne_5class.png"
fig.savefig(outpath, dpi=200, bbox_inches="tight")
print(f"\n保存: {outpath}")
plt.close()
