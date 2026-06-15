"""
六种流量 t-SNE 联合可视化
正常 + Scan + SSH + SYN Flood + DDoS + APT
"""
import csv, json, math, warnings
from pathlib import Path
import numpy as np
from sklearn.manifold import TSNE
from sklearn.decomposition import PCA
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

warnings.filterwarnings("ignore")

BASE = Path(r"D:\Claude  deepseek")
DATA_DIR = BASE / "实验生成数据"
OUTPUT_DIR = BASE / "超参数实验结果" / "figures"
OUTPUT_DIR.mkdir(exist_ok=True)
FEATURE_LIST_FILE = BASE / "feature_list.json"
SEED = 42

np.random.seed(SEED)

plt.rcParams["font.sans-serif"] = ["SimHei", "Microsoft YaHei", "DejaVu Sans"]
plt.rcParams["axes.unicode_minus"] = False


def load_features():
    with open(FEATURE_LIST_FILE, "r") as f:
        return json.load(f)


def load_csv(filepath):
    features = load_features()
    with open(filepath, "r", encoding="utf-8", errors="replace") as f:
        reader = csv.reader(f)
        headers = [h.strip() for h in next(reader)]
        col_idx = {h: i for i, h in enumerate(headers)}
        rows = [row for row in reader if row and len(row) >= len(headers)]

    X = np.zeros((len(rows), len(features)), dtype=np.float32)
    for j, feat in enumerate(features):
        if feat in col_idx:
            idx = col_idx[feat]
            for i, row in enumerate(rows):
                try:
                    v = float(row[idx])
                    if math.isfinite(v):
                        X[i, j] = v
                except (ValueError, TypeError):
                    pass
    return X


def main():
    print("加载数据...")

    # 加载所有流量
    X_normal = load_csv(DATA_DIR / "normal.csv")
    X_scan = load_csv(DATA_DIR / "scan.csv")
    X_ssh = load_csv(DATA_DIR / "ssh_bruteforce.csv")
    X_syn = load_csv(DATA_DIR / "syn_flood.csv")
    X_ddos = load_csv(DATA_DIR / "ddos_flows.csv")
    X_apt = load_csv(DATA_DIR / "apt_flows.csv")

    dim = X_normal.shape[1]

    # 采样：大流量文件采样，小文件全取
    def sample(X, n, label):
        if len(X) > n:
            idx = np.random.choice(len(X), n, replace=False)
            print(f"  {label}: {len(X)} -> {n} (采样)")
            return X[idx]
        print(f"  {label}: {len(X)} 条 (全取)")
        return X

    X_normal_s = sample(X_normal, 500, "正常流量")
    X_scan_s = sample(X_scan, 500, "Scan")
    X_ssh_s = sample(X_ssh, 500, "SSH暴力破解")
    X_syn_s = sample(X_syn, 500, "SYN Flood")
    X_ddos_s = sample(X_ddos, 500, "DDoS")
    X_apt_s = sample(X_apt, 500, "APT")

    # 合并 + 归一化
    X_all = np.concatenate([X_normal_s, X_scan_s, X_ssh_s, X_syn_s, X_ddos_s, X_apt_s], axis=0)
    mean = X_all.mean(axis=0, keepdims=True)
    std = X_all.std(axis=0, keepdims=True)
    std[std == 0] = 1.0
    X_all = (X_all - mean) / std

    n_list = [len(X_normal_s), len(X_scan_s), len(X_ssh_s), len(X_syn_s),
              len(X_ddos_s), len(X_apt_s)]
    labels = ["Normal", "Scan", "SSH Brute Force", "SYN Flood", "DDoS", "APT"]

    print(f"合并: {X_all.shape[0]} 条, {dim}维")

    # PCA 预降维到 50 维（加速 t-SNE）
    print("PCA 预降维 77 -> 50...")
    pca = PCA(n_components=50, random_state=SEED)
    X_pca = pca.fit_transform(X_all)
    print(f"  PCA 累计解释方差: {pca.explained_variance_ratio_.sum():.1%}")

    # t-SNE
    print("t-SNE 降维中 (perplexity=30, 可能需要 1-2 分钟)...")
    tsne = TSNE(n_components=2, perplexity=30, random_state=SEED,
                max_iter=1000, n_jobs=1, verbose=0)
    X_tsne = tsne.fit_transform(X_pca)

    # 绘图
    print("绘制...")
    fig, ax = plt.subplots(figsize=(12, 10))

    colors = ["#2ca02c", "#d62728", "#ff7f0e", "#9467bd", "#1f77b4", "#8c564b"]
    markers = ["o", "s", "^", "D", "v", "P"]
    sizes = [30, 35, 35, 35, 35, 50]

    start = 0
    for i, (n, lbl, c, m, s) in enumerate(zip(n_list, labels, colors, markers, sizes)):
        end = start + n
        ax.scatter(X_tsne[start:end, 0], X_tsne[start:end, 1],
                   c=c, marker=m, s=s, label=lbl, alpha=0.6,
                   edgecolors="white", linewidth=0.3, zorder=3)
        start = end

    ax.set_xlabel("t-SNE Component 1", fontsize=12)
    ax.set_ylabel("t-SNE Component 2", fontsize=12)
    ax.set_title("六种流量 t-SNE 特征分布 (77维 -> 2维)", fontsize=14, fontweight="bold")
    ax.legend(fontsize=10, loc="upper right", framealpha=0.9,
              markerscale=1.5, ncol=2)
    ax.grid(True, alpha=0.15)
    ax.set_facecolor("#f8f8f8")

    plt.tight_layout()
    out = OUTPUT_DIR / "tsne_all_6types.png"
    fig.savefig(out, dpi=250, bbox_inches="tight")
    plt.close()
    print(f"已保存: {out}")

    # ========== 第二张: 分类别子图 ==========
    fig, axes = plt.subplots(2, 3, figsize=(16, 11))

    start = 0
    for i, (n, lbl, c) in enumerate(zip(n_list, labels, colors)):
        ax = axes[i // 3, i % 3]
        end = start + n
        # 灰色背景点
        mask = np.ones(len(X_tsne), dtype=bool)
        mask[start:end] = False
        ax.scatter(X_tsne[mask, 0], X_tsne[mask, 1],
                   c="lightgray", s=5, alpha=0.15, zorder=1)
        # 当前类别高亮
        ax.scatter(X_tsne[start:end, 0], X_tsne[start:end, 1],
                   c=c, s=25, alpha=0.7, edgecolors="white", linewidth=0.2, zorder=3,
                   label=lbl)
        ax.set_title(f"{lbl} (n={n})", fontsize=11, fontweight="bold")
        ax.set_xticks([])
        ax.set_yticks([])
        start = end

    plt.suptitle("六种流量 t-SNE 特征分布 (分类型高亮)", fontsize=14, fontweight="bold")
    plt.tight_layout()
    out = OUTPUT_DIR / "tsne_all_6types_split.png"
    fig.savefig(out, dpi=200, bbox_inches="tight")
    plt.close()
    print(f"已保存: {out}")

    print("Done.")


if __name__ == "__main__":
    main()
