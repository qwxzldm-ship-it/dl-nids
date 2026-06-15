"""技术路线图 — 简洁流程图风格"""
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch

plt.rcParams.update({
    "font.family": "sans-serif",
    "font.sans-serif": ["Microsoft YaHei", "SimHei", "Arial"],
    "axes.unicode_minus": False,
    "font.size": 9,
    "figure.dpi": 200,
    "savefig.dpi": 200,
    "savefig.bbox": "tight",
    "savefig.pad_inches": 0.1,
})

fig, ax = plt.subplots(figsize=(8, 5.5))
ax.set_xlim(0, 8)
ax.set_ylim(0, 5.5)
ax.set_aspect("equal")
ax.axis("off")
fig.patch.set_facecolor("white")

def main_box(ax, x, y, w, h, color, title, sub=""):
    """主流程框：彩色标题 + 灰色说明"""
    b = FancyBboxPatch((x - w/2, y - h/2), w, h,
                       boxstyle="round,pad=0.12", facecolor=color,
                       edgecolor="white", linewidth=1.5, zorder=2)
    ax.add_patch(b)
    ax.text(x, y + 0.05, title, ha="center", va="center", fontsize=9,
            color="white", fontweight="bold", zorder=3)
    if sub:
        ax.text(x, y - 0.18, sub, ha="center", va="center", fontsize=6.5,
                color="#eeeeee", zorder=3)

def sub_box(ax, x, y, w, h, color, text):
    """子流程框：浅色背景 + 深色文字"""
    b = FancyBboxPatch((x - w/2, y - h/2), w, h,
                       boxstyle="round,pad=0.08", facecolor=color,
                       edgecolor="#cccccc", linewidth=1, zorder=2)
    ax.add_patch(b)
    ax.text(x, y, text, ha="center", va="center", fontsize=7,
            color="#333333", zorder=3)

def arrow(x1, y1, x2, y2, lw=2, color="#999999"):
    ax.annotate("", xy=(x2, y2), xytext=(x1, y1),
                arrowprops=dict(arrowstyle="->", color=color, lw=lw))

C1 = "#4A90D9"
C2 = "#6CB56C"
C3 = "#E8844A"
C4 = "#D9647A"

# Title
ax.text(4, 6.85, "技术路线图", ha="center", fontsize=14, fontweight="bold", color="#1A1A2E")

# ===== 数据准备 =====
main_box(ax, 4, 6.2, 6.5, 0.55, C1,
         "数据准备",
         "CIC-IDS-2017  →  CICFlowMeter (77维Flow特征)  →  预处理  →  6:2:2划分五类")
arrow(4, 5.9, 4, 5.7)

# ===== 模型构建 =====
main_box(ax, 4, 5.45, 6.5, 0.55, C2,
         "模型构建",
         "CNN-1D (卷积特征提取)   |   AE+分类头 (两阶段训练)   |   LSTM (双向时序建模)")
for cx, label in [(1.6, "CNN-1D\n31K参数"), (4, "AE+分类头\n25K参数"), (6.4, "LSTM\n2.5M参数")]:
    sub_box(ax, cx, 4.85, 1.7, 0.5, "#dcedc8", label)
arrow(4, 4.6, 4, 4.4)

# ===== 实验分析 =====
main_box(ax, 4, 4.15, 6.5, 0.55, C3,
         "实验分析",
         "性能对比  →  组件消融  →  超参数敏感性  →  类别不平衡处理 (SMOTE / 欠采样 / 混合策略)")
arrow(4, 3.85, 4, 3.65)

# ===== 系统实现 =====
main_box(ax, 4, 3.4, 6.5, 0.55, C4,
         "系统实现",
         "Flask 后端 API  +  Vue.js 前端  +  ECharts 可视化  →  Web 入侵检测平台")

# Save
out = r"D:\Claude  deepseek\图表生成\技术路线图.png"
fig.savefig(out, dpi=200, facecolor="white")
plt.close()
print(f"Saved: {out}")
