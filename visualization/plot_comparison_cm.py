"""
生成对比实验的混淆矩阵图
DDoS + APT 两个场景，传统方法 + 本文方法
"""
import json, warnings
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.metrics import ConfusionMatrixDisplay

warnings.filterwarnings("ignore")

BASE = Path(r"D:\Claude  deepseek")
OUTPUT_DIR = BASE / "超参数实验结果" / "figures"
OUTPUT_DIR.mkdir(exist_ok=True)

plt.rcParams["font.sans-serif"] = ["SimHei", "Microsoft YaHei", "DejaVu Sans"]
plt.rcParams["axes.unicode_minus"] = False

# 加载结果
with open(BASE / "超参数实验结果" / "traditional_vs_ours.json", "r", encoding="utf-8") as f:
    all_results = json.load(f)

# 8个混淆矩阵: 2场景 x 4方法
fig, axes = plt.subplots(2, 4, figsize=(18, 9))

methods = [
    ("IF", "Isolation Forest\n(传统方法)"),
    ("OCSVM", "One-Class SVM\n(传统方法)"),
    ("AE", "AE\n(本文方法)"),
    ("LSTMAE", "LSTM-AE\n(本文方法)"),
]

scenarios = ["DDoS", "APT"]
scenario_labels = {"DDoS": "DDoS攻击", "APT": "APT攻击"}

for row, scenario in enumerate(scenarios):
    for col, (key, title) in enumerate(methods):
        ax = axes[row, col]
        m = all_results[scenario][key]["metrics"]
        cm = np.array([[m["TN"], m["FP"]], [m["FN"], m["TP"]]])

        disp = ConfusionMatrixDisplay(confusion_matrix=cm,
                                       display_labels=["Normal", "Attack"])
        disp.plot(ax=ax, cmap="Blues", colorbar=False, values_format="d")

        ax.set_title(f"{title}\n{scenario_labels[scenario]}", fontsize=11, fontweight="bold")
        ax.set_xlabel("Predicted", fontsize=9)
        ax.set_ylabel("True", fontsize=9)

        # 添加F1标注
        f1 = m["F1"]
        ax.text(0.5, -0.18, f"F1={f1:.4f}  Prec={m['Precision']:.4f}  Rec={m['Recall']:.4f}",
                transform=ax.transAxes, ha="center", fontsize=8,
                bbox=dict(boxstyle="round,pad=0.3", facecolor="lightyellow", alpha=0.8))

plt.suptitle("传统方法与本文方法混淆矩阵对比 (DDoS & APT)", fontsize=14, fontweight="bold", y=1.02)
plt.tight_layout()
out = OUTPUT_DIR / "cm_traditional_vs_ours.png"
fig.savefig(out, dpi=200, bbox_inches="tight")
plt.close()
print(f"已保存: {out}")

# ======================== 单独的大图版（适合论文） ========================
# 每行一个场景，只显示本文方法 vs 最好的传统方法

for scenario in scenarios:
    fig, axes = plt.subplots(1, 3, figsize=(14, 4.5))

    # IF, AE, LSTM-AE
    for col, (key, title) in enumerate([
        ("IF", "Isolation Forest\n(传统方法)"),
        ("AE", "AE\n(本文方法)"),
        ("LSTMAE", "LSTM-AE\n(本文方法)"),
    ]):
        ax = axes[col]
        m = all_results[scenario][key]["metrics"]
        cm = np.array([[m["TN"], m["FP"]], [m["FN"], m["TP"]]])

        disp = ConfusionMatrixDisplay(confusion_matrix=cm,
                                       display_labels=["Normal", "Attack"])
        disp.plot(ax=ax, cmap="Blues", colorbar=False, values_format="d")

        ax.set_title(title, fontsize=12, fontweight="bold")
        ax.set_xlabel("Predicted", fontsize=10)
        ax.set_ylabel("True", fontsize=10)

        f1 = m["F1"]
        ax.text(0.5, -0.22,
                f"F1={f1:.4f}  Prec={m['Precision']:.4f}  "
                f"Rec={m['Recall']:.4f}  FPR={m['FPR']:.2%}",
                transform=ax.transAxes, ha="center", fontsize=9,
                bbox=dict(boxstyle="round,pad=0.3", facecolor="lightyellow", alpha=0.8))

    plt.suptitle(f"{scenario_labels[scenario]} — 传统方法与本文方法检测效果对比",
                 fontsize=13, fontweight="bold")
    plt.tight_layout()
    out = OUTPUT_DIR / f"cm_compare_{scenario.lower()}.png"
    fig.savefig(out, dpi=200, bbox_inches="tight")
    plt.close()
    print(f"已保存: {out}")

print("Done.")
