"""神经网络结构图 — 中文标注 + 增强视觉风格."""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch, Arc
from matplotlib.patheffects import withStroke
import numpy as np

OUT_DIR = r"D:\Claude  deepseek\图表生成"

# ── 全局风格 ──────────────────────────────────────────────────────
plt.rcParams.update({
    "font.family": "sans-serif",
    "font.sans-serif": ["Microsoft YaHei", "SimHei", "Arial", "DejaVu Sans"],
    "axes.unicode_minus": False,
    "font.size": 8,
    "figure.dpi": 300,
    "savefig.dpi": 300,
    "savefig.bbox": "tight",
    "savefig.pad_inches": 0.06,
})

# ── 配色体系 ──────────────────────────────────────────────────────
C_CONV   = "#4A90D9"   # 卷积层 - 蓝
C_FC     = "#E8844A"   # 全连接 - 橙
C_POOL   = "#6CB56C"   # 池化 - 绿
C_LSTM   = "#9B7EC4"   # 循环层 - 紫
C_INPUT  = "#5B9C8F"   # 输入 - 青
C_OUTPUT = "#D9647A"   # 输出 - 红
C_BOTTLN = "#E8C84A"   # 瓶颈 - 金
C_LINE   = "#3A3A5C"   # 连线 - 深灰
C_BG     = "#FAFBFC"   # 画布背景
C_SHADOW = "#D0D0D8"   # 阴影色

# 渐变辅助
def lighten(hex_color, factor=0.35):
    """返回更亮的颜色"""
    c = hex_color.lstrip("#")
    r, g, b = int(c[0:2], 16), int(c[2:4], 16), int(c[4:6], 16)
    r = int(r + (255 - r) * factor)
    g = int(g + (255 - g) * factor)
    b = int(b + (255 - b) * factor)
    return f"#{r:02x}{g:02x}{b:02x}"

def darken(hex_color, factor=0.25):
    """返回更暗的颜色"""
    c = hex_color.lstrip("#")
    r, g, b = int(c[0:2], 16), int(c[2:4], 16), int(c[4:6], 16)
    r = int(r * (1 - factor))
    g = int(g * (1 - factor))
    b = int(b * (1 - factor))
    return f"#{r:02x}{g:02x}{b:02x}"

# ── 绘图工具 ──────────────────────────────────────────────────────

def draw_layer(ax, x, y, w, h, label, sublabel=None, color=C_FC, fontsize=7,
               subsize=5.5, shadow=True, zorder=2):
    """绘制带阴影和渐变效果的层块。"""
    if shadow:
        shadow_box = FancyBboxPatch((x - w/2 + 0.04, y - h/2 - 0.04), w, h,
                                    boxstyle="round,pad=0.1", facecolor=C_SHADOW,
                                    edgecolor="none", linewidth=0, zorder=zorder-1, alpha=0.5)
        ax.add_patch(shadow_box)

    fill = lighten(color, 0.55)
    edge = darken(color, 0.2)
    box = FancyBboxPatch((x - w/2, y - h/2), w, h,
                         boxstyle="round,pad=0.1", facecolor=fill,
                         edgecolor=edge, linewidth=0.9, zorder=zorder)
    ax.add_patch(box)

    # 顶部色条
    bar_h = 0.08
    bar = FancyBboxPatch((x - w/2 + 0.03, y + h/2 - bar_h - 0.02), w - 0.06, bar_h,
                         boxstyle="round,pad=0.03", facecolor=color,
                         edgecolor="none", linewidth=0, alpha=0.55, zorder=zorder+1)
    ax.add_patch(bar)

    # 文字带描边
    if sublabel:
        ax.text(x, y + 0.06, label, ha="center", va="center", fontsize=fontsize,
                color="#1A1A2E", fontweight="bold", zorder=zorder+2)
        ax.text(x, y - 0.16, sublabel, ha="center", va="top", fontsize=subsize,
                color="#5A5A7A", zorder=zorder+2)
    else:
        ax.text(x, y, label, ha="center", va="center", fontsize=fontsize,
                color="#1A1A2E", fontweight="bold", zorder=zorder+2)

def draw_arrow(ax, x1, y1, x2, y2, color=C_LINE, lw=0.9, zorder=1, style="simple"):
    """绘制连接箭头。"""
    if style == "simple":
        ax.annotate("", xy=(x2, y2), xytext=(x1, y1),
                    arrowprops=dict(arrowstyle="->", color=color, lw=lw,
                                   connectionstyle="arc3,rad=0"), zorder=zorder)
    else:
        ax.annotate("", xy=(x2, y2), xytext=(x1, y1),
                    arrowprops=dict(arrowstyle="->", color=color, lw=lw,
                                   connectionstyle=f"arc3,rad={style}"), zorder=zorder)

def draw_vertical_arrow(ax, x, y1, y2, color=C_LINE, lw=0.9, zorder=1):
    """垂直向下的箭头。"""
    ax.annotate("", xy=(x, y2), xytext=(x, y1),
                arrowprops=dict(arrowstyle="->", color=color, lw=lw,
                               connectionstyle="arc3,rad=0"), zorder=zorder)

def draw_section_label(ax, x, y, text, color):
    """区域标签（Encoder/Decoder 等）。"""
    ax.text(x, y, text, fontsize=7, color=color, fontweight="bold", ha="center",
            bbox=dict(boxstyle="round,pad=0.2", fc=lighten(color, 0.75),
                      ec=color, linewidth=0.6, alpha=0.9))

def draw_shape_anno(ax, x, y, text, color="#888888"):
    """张量形状标注（斜体灰色小字）。"""
    ax.text(x, y, text, fontsize=5.5, color=color, ha="center", style="italic")

# ===================================================================
# 图1: CNN-1D
# ===================================================================
def draw_cnn1d():
    fig, ax = plt.subplots(figsize=(9.5, 2.6))
    ax.set_xlim(0, 14)
    ax.set_ylim(-1.5, 1.5)
    ax.set_aspect("equal")
    ax.axis("off")
    fig.patch.set_facecolor(C_BG)
    ax.patch.set_facecolor(C_BG)

    y = 0.15
    layers = [
        (1.0,  "输入层\n77维特征", None, C_INPUT, 1.3, 0.95),
        (2.7,  "一维卷积\n1→16, k=3", "BN + ReLU", C_CONV, 1.4, 0.95),
        (4.4,  "一维卷积\n16→32, k=3", "BN + ReLU", C_CONV, 1.4, 0.95),
        (6.1,  "一维卷积\n32→64, k=3", "BN + ReLU", C_CONV, 1.4, 0.95),
        (7.8,  "自适应\n平均池化", "64→64(压缩)", C_POOL, 1.3, 0.9),
        (9.5,  "全连接\n64→64", "ReLU + Dropout 0.3", C_FC, 1.4, 0.95),
        (11.2, "全连接\n64→5", "Softmax", C_FC, 1.3, 0.9),
        (12.8, "输出\n5分类", None, C_OUTPUT, 1.1, 0.8),
    ]

    for x, label, sub, color, w, h in layers:
        draw_layer(ax, x, y, w, h, label, sub, color)

    for i in range(len(layers) - 1):
        x1 = layers[i][0] + layers[i][4]/2
        x2 = layers[i+1][0] - layers[i+1][4]/2
        draw_arrow(ax, x1, y, x2, y)

    draw_shape_anno(ax, 1.0, -0.62, "(N, 77)")
    draw_shape_anno(ax, 2.7, -0.72, "(N, 1, 77)")
    ax.text(1.9, 0.75, "reshape", fontsize=5.5, color="#888888", ha="center", style="italic")

    ax.set_title("CNN-1D  网络结构", fontsize=11, fontweight="bold", color="#1A1A2E", pad=10)
    fig.tight_layout(pad=0.6)
    fig.savefig(f"{OUT_DIR}\\arch_cnn1d.png", dpi=300, facecolor=C_BG)
    fig.savefig(f"{OUT_DIR}\\arch_cnn1d.pdf", dpi=300, facecolor=C_BG)
    plt.close()
    print("Saved: arch_cnn1d.png / arch_cnn1d.pdf")


# ===================================================================
# 图2: AE + 分类头
# ===================================================================
def draw_ae_classifier():
    fig, ax = plt.subplots(figsize=(10.5, 5.2))
    ax.set_xlim(0, 14)
    ax.set_ylim(-3.2, 3.2)
    ax.set_aspect("equal")
    ax.axis("off")
    fig.patch.set_facecolor(C_BG)
    ax.patch.set_facecolor(C_BG)

    ey = 1.8   # AE 分支 y
    cy = -1.8  # 分类分支 y

    # ── 编码器（上排左半） ──
    enc = [
        (1.0, "输入层\n77维", None, C_INPUT, 1.2, 0.9),
        (2.7, "全连接\n77→64", "ReLU", C_FC, 1.2, 0.9),
        (4.4, "全连接\n64→16", None, C_FC, 1.2, 0.9),
    ]
    for x, label, sub, color, w, h in enc:
        draw_layer(ax, x, ey, w, h, label, sub, color)
    for i in range(len(enc) - 1):
        draw_arrow(ax, enc[i][0]+enc[i][4]/2, ey, enc[i+1][0]-enc[i+1][4]/2, ey)

    # ── 瓶颈层 ──
    draw_layer(ax, 6.0, ey, 1.4, 0.95, "瓶颈层\n16维", "潜在表示", C_BOTTLN)
    draw_arrow(ax, 4.4+0.6, ey, 6.0-0.7, ey)

    # ── 解码器（上排右半） ──
    dec = [
        (7.6, "全连接\n16→64", "ReLU", C_FC, 1.2, 0.9),
        (9.3, "全连接\n64→77", "Sigmoid", C_FC, 1.2, 0.9),
        (11.0, "重构输出\n77维", None, C_POOL, 1.2, 0.85),
    ]
    for x, label, sub, color, w, h in dec:
        draw_layer(ax, x, ey, w, h, label, sub, color)
    draw_arrow(ax, 6.0+0.7, ey, 7.6-0.6, ey)
    draw_arrow(ax, 7.6+0.6, ey, 9.3-0.6, ey)
    draw_arrow(ax, 9.3+0.6, ey, 11.0-0.6, ey)

    # ── 分类分支（下排）──
    draw_vertical_arrow(ax, 6.0, ey-0.48, cy+0.5)

    cls = [
        (6.0, "全连接\n16→64", "ReLU + Dropout 0.3", C_FC, 1.5, 0.95),
        (7.8, "全连接\n64→5", "Softmax", C_FC, 1.3, 0.9),
        (9.5, "分类输出\n5类", None, C_OUTPUT, 1.2, 0.85),
    ]
    for x, label, sub, color, w, h in cls:
        draw_layer(ax, x, cy, w, h, label, sub, color)
    draw_arrow(ax, 6.0+0.75, cy, 7.8-0.65, cy)
    draw_arrow(ax, 7.8+0.65, cy, 9.5-0.6, cy)

    # ── 区域标签 ──
    draw_section_label(ax, 2.7, ey+0.75, "编码器 Encoder", "#C0392B")
    draw_section_label(ax, 9.3, ey+0.75, "解码器 Decoder", "#2471A3")
    draw_section_label(ax, 7.8, cy-0.75, "分类头 Classifier", "#1E8449")

    # ── 训练阶段说明 ──
    ax.text(4.5, -2.85, "阶段一：无监督预训练 — 用全部五类流量学习重建（MSE 损失）",
            fontsize=7.5, color="#3A3A3A", ha="center")
    ax.text(7.8, -3.05, "阶段二：有监督微调 — 用带标签数据学习分类（交叉熵损失）",
            fontsize=7.5, color="#3A3A3A", ha="center")

    # ── 形状标注 ──
    draw_shape_anno(ax, 1.0, ey-0.68, "(N, 77)")
    draw_shape_anno(ax, 6.0, ey-0.72, "(N, 16)")
    draw_shape_anno(ax, 6.0, cy-0.72, "(N, 16)")
    draw_shape_anno(ax, 9.5, cy-0.62, "(N, 5)")

    ax.set_title("AE + 分类头  网络结构", fontsize=11, fontweight="bold", color="#1A1A2E", pad=10)
    fig.tight_layout(pad=0.6)
    fig.savefig(f"{OUT_DIR}\\arch_ae_classifier.png", dpi=300, facecolor=C_BG)
    fig.savefig(f"{OUT_DIR}\\arch_ae_classifier.pdf", dpi=300, facecolor=C_BG)
    plt.close()
    print("Saved: arch_ae_classifier.png / arch_ae_classifier.pdf")


# ===================================================================
# 图3: LSTM (双向)
# ===================================================================
def draw_lstm():
    fig, ax = plt.subplots(figsize=(11.0, 4.0))
    ax.set_xlim(0, 14)
    ax.set_ylim(-2.6, 2.6)
    ax.set_aspect("equal")
    ax.axis("off")
    fig.patch.set_facecolor(C_BG)
    ax.patch.set_facecolor(C_BG)

    y = 0

    # 输入层
    draw_layer(ax, 1.0, y, 1.2, 0.95, "输入层\n77维", None, C_INPUT)
    draw_shape_anno(ax, 1.0, -0.68, "(N, 77)")
    ax.text(1.0, 0.72, "reshape → (N, 1, 77)", fontsize=5, color="#888888", ha="center", style="italic")

    # ── BiLSTM 大框 ──
    bx, bw, bh = 4.0, 4.2, 1.9
    lstm_bg = FancyBboxPatch((bx - bw/2, y - bh/2), bw, bh,
                             boxstyle="round,pad=0.2", facecolor=lighten(C_LSTM, 0.7),
                             edgecolor=C_LSTM, linewidth=1.0, zorder=1)
    ax.add_patch(lstm_bg)

    # 四个 LSTM 单元
    cell_w, cell_h = 1.3, 0.52
    positions = [
        (bx - 1.0, y + 0.42, "前向 LSTM 第1层"),
        (bx + 1.0, y + 0.42, "反向 LSTM 第1层"),
        (bx - 1.0, y - 0.42, "前向 LSTM 第2层"),
        (bx + 1.0, y - 0.42, "反向 LSTM 第2层"),
    ]
    for cx, cy, label in positions:
        cell = FancyBboxPatch((cx - cell_w/2, cy - cell_h/2), cell_w, cell_h,
                              boxstyle="round,pad=0.06", facecolor="white",
                              edgecolor=darken(C_LSTM, 0.15), linewidth=0.6, zorder=2)
        ax.add_patch(cell)
        ax.text(cx, cy, label, ha="center", va="center", fontsize=5.5,
                color="#3A2A5A", fontweight="bold", zorder=3)

    # LSTM 层间箭头
    for lx in [bx - 1.0, bx + 1.0]:
        ax.annotate("", xy=(lx, y - 0.16), xytext=(lx, y + 0.16),
                    arrowprops=dict(arrowstyle="->", color=C_LSTM, lw=0.5), zorder=2)

    # LSTM 大框标题
    ax.text(bx, y + bh/2 + 0.22, "双向 LSTM（隐藏维度=128，2层，Dropout=0.3）",
            fontsize=6.5, color=C_LSTM, ha="center", fontweight="bold")
    ax.text(bx, y - bh/2 - 0.2, "输入: (N, 1, 77) → 输出: (N, 1, 256)",
            fontsize=5.5, color="#888888", ha="center", style="italic")

    # 前向/反向标签
    ax.text(bx - 1.0, y + 0.9, "→ 前向传播", fontsize=5, color="#5A4A7A", ha="center")
    ax.text(bx + 1.0, y + 0.9, "← 反向传播", fontsize=5, color="#5A4A7A", ha="center")

    # 输入箭头
    draw_arrow(ax, 1.0+0.6, y, bx-bw/2, y)

    # 拼接层
    concat_x = bx + bw/2 + 1.0
    draw_layer(ax, concat_x, y, 1.5, 0.9, "拼接层\nh_last 拼接", "256维", C_BOTTLN)
    draw_arrow(ax, bx+bw/2, y, concat_x-0.75, y)

    # 分类头
    cls_layers = [
        (concat_x + 1.9, "全连接\n256→128", "ReLU + Dropout 0.3", C_FC, 1.5, 0.95),
        (concat_x + 3.6, "全连接\n128→5", "Softmax", C_FC, 1.3, 0.9),
        (concat_x + 5.2, "分类输出\n5类", None, C_OUTPUT, 1.2, 0.85),
    ]
    for x, label, sub, color, w, h in cls_layers:
        draw_layer(ax, x, y, w, h, label, sub, color)
    draw_arrow(ax, concat_x+0.75, y, concat_x+1.9-0.75, y)
    draw_arrow(ax, concat_x+1.9+0.75, y, concat_x+3.6-0.65, y)
    draw_arrow(ax, concat_x+3.6+0.65, y, concat_x+5.2-0.6, y)

    draw_shape_anno(ax, concat_x, -0.68, "(N, 256)")
    draw_shape_anno(ax, concat_x+5.2, -0.62, "(N, 5)")

    ax.set_title("LSTM（双向） 网络结构", fontsize=11, fontweight="bold", color="#1A1A2E", pad=10)
    fig.tight_layout(pad=0.6)
    fig.savefig(f"{OUT_DIR}\\arch_lstm.png", dpi=300, facecolor=C_BG)
    fig.savefig(f"{OUT_DIR}\\arch_lstm.pdf", dpi=300, facecolor=C_BG)
    plt.close()
    print("Saved: arch_lstm.png / arch_lstm.pdf")


# ===================================================================
# 图4: 三模型并列总览
# ===================================================================
def draw_combined_overview():
    fig, axes = plt.subplots(3, 1, figsize=(8.5, 7.5))
    fig.patch.set_facecolor(C_BG)
    fig.subplots_adjust(hspace=0.6)

    for ax in axes:
        ax.set_xlim(0, 12)
        ax.set_ylim(-1.6, 1.6)
        ax.set_aspect("equal")
        ax.axis("off")
        ax.patch.set_facecolor(C_BG)

    titles = ["(a)  CNN-1D", "(b)  AE + 分类头", "(c)  LSTM（双向）"]
    accent_colors = ["#2471A3", "#1E8449", "#8E44AD"]

    # ── (a) CNN-1D ──
    ax = axes[0]
    y = 0
    cnn = [
        (0.7, "输入\n77维", C_INPUT, 0.85, 0.78),
        (2.0, "Conv1D\n1→16", C_CONV, 0.95, 0.78),
        (3.3, "Conv1D\n16→32", C_CONV, 0.95, 0.78),
        (4.6, "Conv1D\n32→64", C_CONV, 0.95, 0.78),
        (6.0, "池化", C_POOL, 0.75, 0.68),
        (7.2, "FC\n64→64", C_FC, 0.9, 0.78),
        (8.5, "FC\n64→5", C_FC, 0.85, 0.78),
        (9.8, "输出\n5类", C_OUTPUT, 0.75, 0.68),
    ]
    for x, label, color, w, h in cnn:
        draw_layer(ax, x, y, w, h, label, None, color=color, fontsize=6, shadow=True)
    for i in range(len(cnn) - 1):
        draw_arrow(ax, cnn[i][0]+cnn[i][3]/2, y, cnn[i+1][0]-cnn[i+1][3]/2, y, lw=0.7)
    ax.text(1.35, 0.68, "reshape", fontsize=5, color="#888888", ha="center", style="italic")
    ax.annotate("BN+ReLU", xy=(2.0, -0.3), fontsize=5, color="#888888", ha="center")
    ax.annotate("BN+ReLU", xy=(3.3, -0.3), fontsize=5, color="#888888", ha="center")
    ax.annotate("BN+ReLU", xy=(4.6, -0.3), fontsize=5, color="#888888", ha="center")
    ax.annotate("ReLU+Drop", xy=(7.2, -0.3), fontsize=5, color="#888888", ha="center")
    ax.set_title(titles[0], fontsize=10, fontweight="bold", color=accent_colors[0], pad=8)

    # ── (b) AE+分类头 ──
    ax = axes[1]
    ey2 = 0.65   # AE 排
    cy2 = -0.8   # 分类排

    # AE 编码器
    ae_enc = [(0.7, "输入\n77维", C_INPUT, 0.85, 0.72),
              (2.1, "FC 77→64\nReLU", C_FC, 1.05, 0.72),
              (3.6, "FC 64→16", C_FC, 0.95, 0.72)]
    for x, label, color, w, h in ae_enc:
        draw_layer(ax, x, ey2, w, h, label, None, color=color, fontsize=5.5)
    draw_arrow(ax, 0.7+0.425, ey2, 2.1-0.525, ey2, lw=0.7)
    draw_arrow(ax, 2.1+0.525, ey2, 3.6-0.475, ey2, lw=0.7)

    # 瓶颈
    draw_layer(ax, 5.1, ey2, 1.1, 0.78, "瓶颈层\n16维", "潜在表示", C_BOTTLN, fontsize=5.5, subsize=5)
    draw_arrow(ax, 3.6+0.475, ey2, 5.1-0.55, ey2, lw=0.7)

    # AE 解码器
    ae_dec = [(6.7, "FC 16→64\nReLU", C_FC, 1.05, 0.72),
              (8.3, "FC 64→77\nSigmoid", C_FC, 1.1, 0.72),
              (9.9, "重构\n77维", C_POOL, 0.8, 0.68)]
    for x, label, color, w, h in ae_dec:
        draw_layer(ax, x, ey2, w, h, label, None, color=color, fontsize=5.5)
    draw_arrow(ax, 5.1+0.55, ey2, 6.7-0.525, ey2, lw=0.7)
    draw_arrow(ax, 6.7+0.525, ey2, 8.3-0.55, ey2, lw=0.7)
    draw_arrow(ax, 8.3+0.55, ey2, 9.9-0.4, ey2, lw=0.7)

    # 分类分支
    draw_vertical_arrow(ax, 5.1, ey2-0.4, cy2+0.35, lw=0.7)
    cls2 = [(5.1, "FC 16→64\nReLU+Drop", C_FC, 1.2, 0.72),
            (6.8, "FC 64→5\nSoftmax", C_FC, 1.05, 0.72),
            (8.3, "输出\n5类", C_OUTPUT, 0.85, 0.68)]
    for x, label, color, w, h in cls2:
        draw_layer(ax, x, cy2, w, h, label, None, color=color, fontsize=5.5)
    draw_arrow(ax, 5.1+0.6, cy2, 6.8-0.525, cy2, lw=0.7)
    draw_arrow(ax, 6.8+0.525, cy2, 8.3-0.425, cy2, lw=0.7)

    # 区域标签
    draw_section_label(ax, 2.1, ey2+0.55, "编码器", "#C0392B")
    draw_section_label(ax, 8.3, ey2+0.55, "解码器", "#2471A3")
    draw_section_label(ax, 6.8, cy2-0.55, "分类头", "#1E8449")
    # 训练阶段
    ax.text(3.8, -1.4, "阶段一：无监督预训练 — 用全部五类流量学习重建（MSE）",
            fontsize=7, color="#3A3A3A", ha="center")
    ax.text(6.8, -1.55, "阶段二：有监督微调 — 用带标签数据学习分类（交叉熵）",
            fontsize=7, color="#3A3A3A", ha="center")
    ax.set_title(titles[1], fontsize=10, fontweight="bold", color=accent_colors[1], pad=8)

    # ── (c) LSTM ──
    ax = axes[2]
    y3 = 0

    draw_layer(ax, 0.7, y3, 0.85, 0.78, "输入\n77维", None, C_INPUT, fontsize=6)

    # BiLSTM 大框
    bx3, bw3, bh3 = 3.0, 3.4, 1.6
    lstm_bg = FancyBboxPatch((bx3-bw3/2, y3-bh3/2), bw3, bh3,
                             boxstyle="round,pad=0.15", facecolor=lighten(C_LSTM, 0.7),
                             edgecolor=C_LSTM, linewidth=0.9, zorder=1)
    ax.add_patch(lstm_bg)
    # 四个 LSTM 单元
    for cx, cy, lbl in [(bx3-0.8, y3+0.35, "前向 LSTM\n第1层"),
                         (bx3+0.8, y3+0.35, "反向 LSTM\n第1层"),
                         (bx3-0.8, y3-0.35, "前向 LSTM\n第2层"),
                         (bx3+0.8, y3-0.35, "反向 LSTM\n第2层")]:
        cell = FancyBboxPatch((cx-0.55, cy-0.22), 1.1, 0.44,
                              boxstyle="round,pad=0.04", facecolor="white",
                              edgecolor=darken(C_LSTM, 0.15), linewidth=0.5, zorder=2)
        ax.add_patch(cell)
        ax.text(cx, cy, lbl, ha="center", va="center", fontsize=4.8,
                color="#3A2A5A", fontweight="bold", zorder=3)
    # 层间箭头
    for lx in [bx3-0.8, bx3+0.8]:
        ax.annotate("", xy=(lx, y3-0.13), xytext=(lx, y3+0.13),
                    arrowprops=dict(arrowstyle="->", color=C_LSTM, lw=0.4), zorder=2)
    ax.text(bx3, y3+bh3/2+0.18, "双向 LSTM（隐藏=128, 2层, Dropout=0.3）",
            fontsize=5.5, color=C_LSTM, ha="center", fontweight="bold")

    draw_arrow(ax, 0.7+0.425, y3, bx3-bw3/2, y3, lw=0.7)

    # 拼接 + 分类头
    concat_x3 = bx3 + bw3/2 + 0.9
    draw_layer(ax, concat_x3, y3, 1.3, 0.78, "拼接\nh_last", "256维", C_BOTTLN, fontsize=5.5, subsize=5)
    draw_arrow(ax, bx3+bw3/2, y3, concat_x3-0.65, y3, lw=0.7)

    lstm_cls = [
        (concat_x3+1.7, "FC\n256→128", C_FC, 1.0, 0.78),
        (concat_x3+3.1, "FC\n128→5", C_FC, 0.9, 0.78),
        (concat_x3+4.4, "输出\n5类", C_OUTPUT, 0.8, 0.68),
    ]
    for x, label, color, w, h in lstm_cls:
        draw_layer(ax, x, y3, w, h, label, None, color=color, fontsize=5.5)
    draw_arrow(ax, concat_x3+0.65, y3, concat_x3+1.7-0.5, y3, lw=0.7)
    draw_arrow(ax, concat_x3+1.7+0.5, y3, concat_x3+3.1-0.45, y3, lw=0.7)
    draw_arrow(ax, concat_x3+3.1+0.45, y3, concat_x3+4.4-0.4, y3, lw=0.7)
    ax.annotate("ReLU+Drop", xy=(concat_x3+1.7, -0.3), fontsize=5, color="#888888", ha="center")

    ax.set_title(titles[2], fontsize=10, fontweight="bold", color=accent_colors[2], pad=8)

    # ── 总标题 ──
    fig.suptitle("模型网络结构总览  —  CIC-IDS-2017  五分类",
                 fontsize=12, fontweight="bold", color="#1A1A2E", y=0.995)

    fig.savefig(f"{OUT_DIR}\\arch_all_models.png", dpi=300, facecolor=C_BG)
    fig.savefig(f"{OUT_DIR}\\arch_all_models.pdf", dpi=300, facecolor=C_BG)
    plt.close()
    print("Saved: arch_all_models.png / arch_all_models.pdf")


# ===================================================================
if __name__ == "__main__":
    draw_cnn1d()
    draw_ae_classifier()
    draw_lstm()
    draw_combined_overview()
    print("\n全部结构图已生成。")
