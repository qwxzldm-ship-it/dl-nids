"""Figure: Class imbalance resampling comparison — per-class F1 grouped bars + overall metrics inset.

Nature-journal style. Core claim: baseline imbalanced data already optimal;
SMOTE marginally helps Bot recall but hurts WebAtk precision;
undersampling uniformly degrades performance.
"""
import matplotlib as mpl
import matplotlib.pyplot as plt
import matplotlib.ticker as mticker
import numpy as np

# ── Nature-style rcParams ──────────────────────────────────────────
mpl.rcParams.update({
    "font.family": "sans-serif",
    "font.sans-serif": ["Microsoft YaHei", "SimHei", "Arial", "DejaVu Sans"],
    "axes.unicode_minus": False,
    "svg.fonttype": "none",
    "pdf.fonttype": 42,
    "font.size": 8,
    "axes.spines.right": False,
    "axes.spines.top": False,
    "axes.linewidth": 0.6,
    "axes.titlesize": 9,
    "axes.labelsize": 8,
    "legend.fontsize": 7,
    "xtick.labelsize": 7,
    "ytick.labelsize": 7,
    "legend.frameon": False,
    "figure.dpi": 300,
    "savefig.dpi": 300,
    "savefig.bbox": "tight",
    "savefig.pad_inches": 0.05,
})

OUT_DIR = r"D:\Claude  deepseek\图表生成"

# ── Data ───────────────────────────────────────────────────────────
classes = ["Normal", "DoS", "DDoS", "Bot", "Web Attack"]
class_cn = ["Normal\n正常流量", "DoS\n拒绝服务", "DDoS\n分布式拒绝服务",
            "Bot\n僵尸网络", "WebAtk\nWeb攻击"]
strategies = ["原始不平衡\n(Baseline)", "SMOTE\n过采样", "随机\n欠采样", "混合策略\n(SMOTE+欠采样)"]

# Per-class F1
f1_data = {
    "原始不平衡\n(Baseline)":       [0.9834, 0.9876, 0.9982, 0.9530, 0.9489],
    "SMOTE\n过采样":                [0.9825, 0.9885, 0.9979, 0.9622, 0.9263],
    "随机\n欠采样":                 [0.9593, 0.9767, 0.9888, 0.8854, 0.8922],
    "混合策略\n(SMOTE+欠采样)":      [0.9779, 0.9856, 0.9970, 0.9279, 0.9321],
}

# Overall metrics
overall = {
    "原始不平衡\n(Baseline)":       {"F1_macro": 0.9742, "Accuracy": 0.9877},
    "SMOTE\n过采样":                {"F1_macro": 0.9715, "Accuracy": 0.9870},
    "随机\n欠采样":                 {"F1_macro": 0.9405, "Accuracy": 0.9699},
    "混合策略\n(SMOTE+欠采样)":      {"F1_macro": 0.9641, "Accuracy": 0.9838},
}

# ── Colors ─────────────────────────────────────────────────────────
# NMI pastel family — low saturation per nature-figure skill policy
C = {
    "Normal":    "#7EA8C4",  # muted blue
    "DoS":       "#E8A87C",  # muted orange
    "DDoS":      "#8BB58B",  # muted green
    "Bot":       "#D9647A",  # accent red — minority highlight
    "WebAtk":    "#9B7EC4",  # accent purple — minority highlight
}
EDGE_MINORITY = "#8B2252"  # darker edge for minority bars

# ── Layout ─────────────────────────────────────────────────────────
fig = plt.figure(figsize=(8.5, 5.2))
fig.patch.set_facecolor("white")

# GridSpec: main bar chart on left 70%, inset metrics on right 30%
gs = fig.add_gridspec(1, 2, width_ratios=[7, 3], wspace=0.08)

# ── Panel A: Grouped bar chart ────────────────────────────────────
ax = fig.add_subplot(gs[0, 0])
ax.set_facecolor("white")

n_strategies = len(strategies)
n_classes = len(classes)
x = np.arange(n_strategies)
bar_width = 0.16
opacity = 0.92

for j, (cls_name, cls_color) in enumerate(zip(classes, C.values())):
    values = [f1_data[s][j] for s in strategies]
    offset = (j - n_classes / 2 + 0.5) * bar_width
    is_minority = cls_name in ("Bot", "WebAtk")

    bars = ax.bar(
        x + offset, values, bar_width,
        label=cls_name,
        color=cls_color,
        edgecolor=EDGE_MINORITY if is_minority else "white",
        linewidth=0.8 if is_minority else 0.3,
        alpha=opacity,
        zorder=3 if is_minority else 2,
    )

    # Value labels on bars
    for bar, val in zip(bars, values):
        va_offset = 0.005
        ax.text(
            bar.get_x() + bar.get_width() / 2,
            bar.get_height() + va_offset,
            f"{val:.3f}",
            ha="center", va="bottom",
            fontsize=4.8, color="#333333",
            fontweight="bold" if is_minority else "normal",
        )

# Y-axis
ax.set_ylabel("F1 Score", fontsize=8.5, fontweight="bold")
ax.set_ylim(0.82, 1.02)
ax.yaxis.set_major_locator(mticker.MultipleLocator(0.04))
ax.yaxis.set_major_formatter(mticker.FormatStrFormatter("%.2f"))

# X-axis
ax.set_xticks(x)
ax.set_xticklabels(strategies, fontsize=7.5)
ax.set_xlim(-0.5, n_strategies - 0.5)

# Grid
ax.yaxis.grid(True, linestyle="--", linewidth=0.3, alpha=0.5, color="#CCCCCC")
ax.set_axisbelow(True)

# Legend — placed at top
legend = ax.legend(
    loc="upper left",
    ncol=5,
    fontsize=6.2,
    handlelength=1.2,
    handleheight=0.7,
    columnspacing=0.8,
    borderpad=0.3,
    labelspacing=0.3,
    frameon=True,
    edgecolor="#E0E0E0",
    facecolor="white",
    framealpha=0.9,
)
legend.set_zorder(10)

# Panel label
ax.text(-0.08, 1.03, "a", transform=ax.transAxes, fontsize=11,
        fontweight="bold", va="bottom", ha="left")

# Title
ax.set_title("Per-Class F1 Score by Resampling Strategy",
             fontsize=9.5, fontweight="bold", pad=8)

# ── Panel B: Overall metrics + minority focus ─────────────────────
ax2 = fig.add_subplot(gs[0, 1])
ax2.set_facecolor("white")

# Sub-panel: overall metrics as compact horizontal bars
y_pos = [2.2, 1.1, 0.0]  # 3 metrics: Acc, F1_macro, best Bot F1
metric_labels = ["Accuracy", "F1 (macro)", "Bot F1\n(best gain)"]

for i, (label, y) in enumerate(zip(metric_labels, y_pos)):
    vals = []
    for s in strategies:
        if label == "Accuracy":
            vals.append(overall[s]["Accuracy"])
        elif label == "F1 (macro)":
            vals.append(overall[s]["F1_macro"])
        else:  # Bot F1
            vals.append(f1_data[s][3])

    # Draw compact dot-and-line for each metric
    colors_dot = ["#555555", "#555555", C["Bot"]]
    for j, (v, s_name) in enumerate(zip(vals, strategies)):
        ax2.plot(j * 0.7 - 0.5, y, "o", color=colors_dot[i],
                 markersize=7 if i < 2 else 8,
                 markeredgecolor="white", markeredgewidth=0.6,
                 zorder=5)
        # Value label
        ax2.text(j * 0.7 - 0.5, y + 0.12, f"{v:.4f}",
                 ha="center", fontsize=5.2, color="#444444")

    # Metric label on left
    ax2.text(-1.8, y, label, ha="left", va="center",
             fontsize=6.5, fontweight="bold", color="#333333")

# Reference lines showing baseline values
baseline_acc = overall["原始不平衡\n(Baseline)"]["Accuracy"]
baseline_f1 = overall["原始不平衡\n(Baseline)"]["F1_macro"]
baseline_bot = f1_data["原始不平衡\n(Baseline)"][3]
for ref_val, y_ref in [(baseline_acc, 2.2), (baseline_f1, 1.1), (baseline_bot, 0.0)]:
    ax2.axhline(y=y_ref, xmin=0.05, xmax=0.28, color="#CCCCCC",
                linewidth=0.5, linestyle="--", zorder=1)

# Bot F1 improvement annotation
bot_baseline = f1_data["原始不平衡\n(Baseline)"][3]
bot_smote = f1_data["SMOTE\n过采样"][3]
delta = bot_smote - bot_baseline
ax2.annotate(
    f"SMOTE → Bot\n+{delta:.4f}",
    xy=(0.7, 0.0), xytext=(1.5, 0.45),
    fontsize=5.5, color=C["Bot"], fontweight="bold",
    arrowprops=dict(arrowstyle="->", color=C["Bot"], lw=0.8,
                    connectionstyle="arc3,rad=0.3"),
    ha="center",
)

# WebAtk F1 drop annotation
web_baseline = f1_data["原始不平衡\n(Baseline)"][4]
web_smote = f1_data["SMOTE\n过采样"][4]
web_delta = web_smote - web_baseline
ax2.annotate(
    f"SMOTE → WebAtk\n{web_delta:.4f}",
    xy=(0.7, -0.45), xytext=(1.5, -0.9),
    fontsize=5.5, color=C["WebAtk"], fontweight="bold",
    arrowprops=dict(arrowstyle="->", color=C["WebAtk"], lw=0.8,
                    connectionstyle="arc3,rad=-0.2"),
    ha="center",
)

# Axes cleanup
ax2.set_xlim(-2.2, 2.5)
ax2.set_ylim(-1.5, 3.0)
ax2.axis("off")

# Panel label
ax2.text(-2.2, 3.0, "b", fontsize=11, fontweight="bold", va="top", ha="left")

# ── Save ───────────────────────────────────────────────────────────
for fmt, dpi in [("png", 300), ("svg", None), ("pdf", None)]:
    fpath = f"{OUT_DIR}\\imbalance_f1_comparison.{fmt}"
    fig.savefig(fpath, dpi=dpi, facecolor="white")
    print(f"Saved: {fpath}")

plt.close()
print("Done: imbalance_f1_comparison")

# ── Bonus: Simple training distribution bar chart ──────────────────
fig2, ax3 = plt.subplots(figsize=(6, 3.5))
fig2.patch.set_facecolor("white")
ax3.set_facecolor("white")

train_dist = {
    "Normal": 17049, "DoS": 13262, "DDoS": 14999,
    "Bot": 865, "Web Attack": 1286,
}
colors_dist = [C["Normal"], C["DoS"], C["DDoS"], C["Bot"], C["WebAtk"]]
edge_dist = ["white", "white", "white", EDGE_MINORITY, EDGE_MINORITY]
lw_dist = [0.3, 0.3, 0.3, 1.2, 1.2]
names = list(train_dist.keys())
counts = list(train_dist.values())

bars = ax3.bar(names, counts, color=colors_dist, edgecolor=edge_dist,
               linewidth=lw_dist, width=0.55, alpha=0.9, zorder=3)

# Value labels
for bar, count in zip(bars, counts):
    ax3.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 200,
             f"{count:,}", ha="center", fontsize=7.5, fontweight="bold",
             color="#333333")

# Highlight minority
ax3.annotate("少数类\n(需重采样)", xy=(3, 865), xytext=(3.5, 6000),
             fontsize=7.5, color=EDGE_MINORITY, fontweight="bold",
             arrowprops=dict(arrowstyle="->", color=EDGE_MINORITY, lw=1.2,
                             connectionstyle="arc3,rad=0.2"),
             bbox=dict(boxstyle="round,pad=0.3", fc="#FFF0F0",
                       ec=EDGE_MINORITY, alpha=0.85))

ax3.set_ylabel("Training Samples", fontsize=8.5, fontweight="bold")
ax3.set_title("CIC-IDS-2017 Training Set — Severe Class Imbalance",
              fontsize=9.5, fontweight="bold", pad=8)
ax3.yaxis.grid(True, linestyle="--", linewidth=0.3, alpha=0.5, color="#CCCCCC")

for fmt, dpi in [("png", 300), ("svg", None), ("pdf", None)]:
    fpath = f"{OUT_DIR}\\imbalance_distribution.{fmt}"
    fig2.savefig(fpath, dpi=dpi, facecolor="white")
    print(f"Saved: {fpath}")

plt.close()
print("Done: imbalance_distribution")
print("\nAll figures generated.")
