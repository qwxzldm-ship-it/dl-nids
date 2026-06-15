"""
生成对比实验图表: 混淆矩阵 + PR曲线 + ROC曲线
"""
import json
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.metrics import ConfusionMatrixDisplay

BASE = Path(r"D:\Claude  deepseek")
OUTPUT_DIR = BASE / "超参数实验结果" / "figures"
OUTPUT_DIR.mkdir(exist_ok=True)

plt.rcParams["font.sans-serif"] = ["SimHei", "Microsoft YaHei", "DejaVu Sans"]
plt.rcParams["axes.unicode_minus"] = False

# 加载结果
with open(BASE / "超参数实验结果" / "supervised_vs_unsupervised.json", "r", encoding="utf-8") as f:
    data = json.load(f)

# ======================== 图1: 混淆矩阵 (3x2) ========================
fig, axes = plt.subplots(2, 3, figsize=(15, 9))

methods = [
    ("RF", "Random Forest\n(有监督·已知攻击)"),
    ("AE", "AE\n(本文·无监督)"),
    ("LSTMAE", "LSTM-AE\n(本文·无监督)"),
]
scenarios = ["DDoS", "APT"]

for row, scenario in enumerate(scenarios):
    for col, (key, title) in enumerate(methods):
        ax = axes[row, col]
        cm_data = data[scenario][key]["cm"]
        cm = np.array(cm_data)
        m = data[scenario][key]["metrics"]

        disp = ConfusionMatrixDisplay(confusion_matrix=cm,
                                       display_labels=["Normal", "Attack"])
        disp.plot(ax=ax, cmap="Blues", colorbar=False, values_format="d")

        ax.set_title(f"{title}\n{scenario} (未知攻击)", fontsize=11, fontweight="bold")
        ax.set_xlabel("Predicted", fontsize=9)
        ax.set_ylabel("True", fontsize=9)

        ax.text(0.5, -0.22,
                f"F1={m['F1']:.4f}  Prec={m['Precision']:.4f}  "
                f"Rec={m['Recall']:.4f}  FPR={m['FPR']:.2%}",
                transform=ax.transAxes, ha="center", fontsize=8,
                bbox=dict(boxstyle="round,pad=0.3", facecolor="lightyellow", alpha=0.8))

plt.suptitle("有监督 vs 无监督: 未知攻击检测混淆矩阵对比",
             fontsize=14, fontweight="bold", y=1.02)
plt.tight_layout()
out = OUTPUT_DIR / "cm_supervised_vs_unsupervised.png"
fig.savefig(out, dpi=200, bbox_inches="tight")
plt.close()
print(f"已保存: {out}")

# ======================== 图2: PR曲线 + ROC曲线 ========================
# 需要重新计算曲线数据... 从实验脚本中提取

# 简化版: 用已知的metrics数据画柱状图对比
fig, axes = plt.subplots(1, 2, figsize=(12, 5))

for ax_idx, scenario in enumerate(scenarios):
    ax = axes[ax_idx]
    methods_labels = ["Random Forest\n(有监督)", "AE\n(无监督)", "LSTM-AE\n(无监督)"]
    keys = ["RF", "AE", "LSTMAE"]
    colors = ["#d62728", "#1f77b4", "#2ca02c"]

    f1_vals = [data[scenario][k]["metrics"]["F1"] for k in keys]
    prec_vals = [data[scenario][k]["metrics"]["Precision"] for k in keys]
    rec_vals = [data[scenario][k]["metrics"]["Recall"] for k in keys]

    x = np.arange(len(methods_labels))
    width = 0.25

    bars1 = ax.bar(x - width, prec_vals, width, label="Precision", color="#1f77b4", edgecolor="white")
    bars2 = ax.bar(x, rec_vals, width, label="Recall", color="#ff7f0e", edgecolor="white")
    bars3 = ax.bar(x + width, f1_vals, width, label="F1", color="#2ca02c", edgecolor="white")

    # 标注数值
    for bar in bars1:
        h = bar.get_height()
        ax.text(bar.get_x() + bar.get_width()/2., h + 0.02, f"{h:.3f}",
                ha="center", va="bottom", fontsize=8, rotation=90)
    for bar in bars2:
        h = bar.get_height()
        ax.text(bar.get_x() + bar.get_width()/2., h + 0.02, f"{h:.3f}",
                ha="center", va="bottom", fontsize=8, rotation=90)
    for bar in bars3:
        h = bar.get_height()
        ax.text(bar.get_x() + bar.get_width()/2., h + 0.02, f"{h:.3f}",
                ha="center", va="bottom", fontsize=8, rotation=90)

    ax.set_xticks(x)
    ax.set_xticklabels(methods_labels, fontsize=9)
    ax.set_ylabel("Score", fontsize=11)
    ax.set_title(f"{scenario} (未知攻击)", fontsize=12, fontweight="bold")
    ax.legend(fontsize=9, loc="lower right")
    ax.set_ylim([0, 1.15])
    ax.grid(axis="y", alpha=0.3)

plt.suptitle("有监督 vs 无监督: 未知攻击检测指标对比",
             fontsize=14, fontweight="bold")
plt.tight_layout()
out = OUTPUT_DIR / "metrics_supervised_vs_unsupervised.png"
fig.savefig(out, dpi=200, bbox_inches="tight")
plt.close()
print(f"已保存: {out}")

print("Done.")
