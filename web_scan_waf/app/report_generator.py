"""检测报告 PDF 生成器 — 专业安全检测报告风格"""
import io
import os
import json
import tempfile
from datetime import datetime
from pathlib import Path

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from fpdf import FPDF


# ====== 中文字体 ======
# Windows 系统自带微软雅黑
_FONT_PATH = None
for candidate in [
    "C:/Windows/Fonts/msyh.ttc",
    "C:/Windows/Fonts/simhei.ttf",
    "C:/Windows/Fonts/simsun.ttc",
]:
    if os.path.exists(candidate):
        _FONT_PATH = candidate
        break


class ReportPDF(FPDF):
    """美观的专业安全检测报告"""

    def __init__(self):
        super().__init__("P", "mm", "A4")
        self.set_auto_page_break(True, 20)
        if _FONT_PATH:
            self.add_font("zh", "", _FONT_PATH, uni=True)
            self.add_font("zh", "B", _FONT_PATH, uni=True)
        self._font = "zh" if _FONT_PATH else "Helvetica"

    # ----- header / footer -----
    def header(self):
        self.set_font(self._font, "B", 9)
        self.set_text_color(100, 100, 100)
        self.cell(0, 6, "DL-NIDS — 深度学习网络入侵检测报告", align="L")
        self.ln(6)
        self.set_draw_color(13, 110, 253)
        self.set_line_width(0.5)
        self.line(self.l_margin, self.get_y(), self.w - self.r_margin, self.get_y())
        self.ln(4)

    def footer(self):
        self.set_y(-18)
        self.set_font(self._font, "", 8)
        self.set_text_color(150, 150, 150)
        self.cell(0, 8, f"第 {self.page_no()} 页 — 生成时间: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}", align="C")

    # ----- helpers -----
    def section_title(self, title):
        self.set_font(self._font, "B", 16)
        self.set_text_color(13, 110, 253)
        self.cell(0, 10, title, new_x="LMARGIN", new_y="NEXT")
        self.set_draw_color(13, 110, 253)
        self.set_line_width(0.3)
        self.line(self.l_margin, self.get_y(), 80, self.get_y())
        self.ln(6)

    def sub_title(self, title):
        self.set_font(self._font, "B", 12)
        self.set_text_color(50, 50, 50)
        self.cell(0, 8, title, new_x="LMARGIN", new_y="NEXT")
        self.ln(2)

    def info_row(self, label, value, col_w=45):
        self.set_font(self._font, "B", 10)
        self.set_text_color(80, 80, 80)
        self.cell(col_w, 7, label + "：")
        self.set_font(self._font, "", 10)
        self.set_text_color(30, 30, 30)
        self.cell(0, 7, str(value), new_x="LMARGIN", new_y="NEXT")

    def body_text(self, text):
        self.set_x(self.l_margin)
        self.set_font(self._font, "", 10)
        self.set_text_color(50, 50, 50)
        self.multi_cell(self.w - self.l_margin - self.r_margin, 6, text)

    def metric_big(self, label, value, x, y, w=50, color=(13, 110, 253)):
        """大号指标卡片"""
        self.set_fill_color(*color)
        self.set_draw_color(*color)
        self.rect(x, y, w, 22, style="DF")
        self.set_xy(x, y + 2)
        self.set_font(self._font, "", 8)
        self.set_text_color(255, 255, 255)
        self.cell(w, 5, label, align="C")
        self.set_xy(x, y + 9)
        self.set_font(self._font, "B", 18)
        self.set_text_color(255, 255, 255)
        self.cell(w, 10, str(value), align="C")


def _make_class_chart(class_counts: dict, total: int) -> str:
    """生成类别分布环形图，返回临时图片路径"""
    labels = list(class_counts.keys())
    values = list(class_counts.values())
    colors = ["#28a745", "#dc3545", "#e05010", "#ffc107", "#6f42c1"]

    fig, ax = plt.subplots(figsize=(5, 4))
    wedges, texts, autotexts = ax.pie(
        values, labels=None, autopct=lambda p: f"{p:.1f}%",
        colors=colors[:len(labels)], startangle=140,
        pctdistance=0.78,
    )
    for t in autotexts:
        t.set_fontsize(9)
        t.set_fontweight("bold")
    # 中心画个圆 → 环形图
    centre = plt.Circle((0, 0), 0.55, fc="white")
    ax.add_artist(centre)
    ax.text(0, 0.05, total, ha="center", va="center", fontsize=24, fontweight="bold", color="#0d6efd")
    ax.text(0, -0.18, "Total Flows", ha="center", va="center", fontsize=10, color="#888")

    ax.legend(
        [f"{l} ({v})" for l, v in zip(labels, values)],
        loc="lower center", ncol=2, fontsize=8,
    )
    ax.set_title("Traffic Classification Distribution", fontsize=13, fontweight="bold", pad=15)

    tmp = tempfile.NamedTemporaryFile(suffix=".png", delete=False)
    fig.savefig(tmp.name, dpi=180, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    return tmp.name


def _make_confidence_chart(confidences: list) -> str:
    """生成置信度分布直方图"""
    fig, ax = plt.subplots(figsize=(5, 3))
    ax.hist(confidences, bins=40, color="#0d6efd", alpha=0.8, edgecolor="white", linewidth=0.5)
    ax.axvline(np.mean(confidences), color="#dc3545", linestyle="--", linewidth=1.5,
               label=f"Mean: {np.mean(confidences):.2%}")
    ax.set_xlabel("Confidence", fontsize=10)
    ax.set_ylabel("Flows", fontsize=10)
    ax.set_title("Detection Confidence Distribution", fontsize=12, fontweight="bold")
    ax.legend(fontsize=9)
    ax.set_xlim(0, 1.05)

    tmp = tempfile.NamedTemporaryFile(suffix=".png", delete=False)
    fig.savefig(tmp.name, dpi=180, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    return tmp.name


def generate_report(experiment: dict) -> bytes:
    """根据实验数据生成 PDF 报告，返回 PDF 字节"""
    pdf = ReportPDF()
    pdf.add_page()

    # ---- 封面区域 ----
    pdf.ln(6)
    pdf.section_title("网络安全检测报告")
    pdf.set_font(pdf._font, "", 11)
    pdf.set_text_color(100, 100, 100)
    pdf.cell(0, 7, "Network Security Detection Report", new_x="LMARGIN", new_y="NEXT")
    pdf.ln(4)

    pdf.set_draw_color(220, 220, 220)
    pdf.line(pdf.l_margin, pdf.get_y(), pdf.w - pdf.r_margin, pdf.get_y())
    pdf.ln(5)

    # 实验基本信息
    pdf.sub_title("检测概况")
    pdf.info_row("实验名称", experiment.get("experiment_name", "-"))
    pdf.info_row("操作者", experiment.get("operator_name", "-"))
    pdf.info_row("检测模型", experiment.get("model_name", "-"))
    pdf.info_row("模型类型", experiment.get("model_type", ""))
    pdf.info_row("检测模式", "多分类 (5-Class)" if experiment.get("mode") == "classification" else "重构误差检测")
    pdf.info_row("检测文件", experiment.get("filename", "-"))
    pdf.info_row("检测时间", (experiment.get("created_at", "") or "").replace("T", " ")[:19])
    pdf.ln(4)

    # 关键指标卡片
    total = experiment.get("total_flows", 0)
    attack = experiment.get("attack_count", 0)
    ratio = experiment.get("attack_ratio", 0)
    avg_conf = experiment.get("avg_confidence", 0)
    elapsed = experiment.get("elapsed_seconds", 0)

    card_y = pdf.get_y() + 2
    pdf.metric_big("总流量", f"{total:,}", pdf.l_margin, card_y, 42, (13, 110, 253))
    pdf.metric_big("攻击流量", f"{attack:,}", pdf.l_margin + 44, card_y, 42, (220, 53, 69))
    pdf.metric_big("攻击占比", f"{ratio:.1%}", pdf.l_margin + 88, card_y, 42, (255, 80, 0))
    pdf.metric_big("平均置信度", f"{avg_conf:.1%}", pdf.l_margin + 132, card_y, 44, (25, 135, 84))
    pdf.ln(28)

    # ---- 分页：图表 ----
    class_counts = experiment.get("class_counts", {})
    if isinstance(class_counts, str):
        try:
            class_counts = json.loads(class_counts)
        except Exception:
            class_counts = {}

    if class_counts:
        chart_path = _make_class_chart(class_counts, total)
        pdf.sub_title("流量分类分布")
        pdf.image(chart_path, x=pdf.l_margin + 5, w=150)
        os.unlink(chart_path)
        pdf.ln(3)

        # 各类别明细表
        pdf.sub_title("各类别明细")
        pdf.set_font(pdf._font, "B", 9)
        pdf.set_fill_color(240, 240, 240)
        cls_colors = {"Normal": "#28a745", "DoS": "#dc3545", "DDoS": "#e05010",
                       "Bot": "#ffc107", "Web Attack": "#6f42c1"}
        col_w = pdf.w - pdf.l_margin - pdf.r_margin
        pdf.cell(col_w * 0.3, 7, "  类别", fill=True)
        pdf.cell(col_w * 0.2, 7, "数量", fill=True, align="C")
        pdf.cell(col_w * 0.25, 7, "占比", fill=True, align="C")
        pdf.cell(col_w * 0.25, 7, "严重程度", fill=True, align="C")
        pdf.ln(7)

        severity = {"Normal": "无威胁", "DoS": "高", "DDoS": "高", "Bot": "中", "Web Attack": "中"}
        for cls_name in ["Normal", "DoS", "DDoS", "Bot", "Web Attack"]:
            count = class_counts.get(cls_name, 0)
            pct = count / total * 100 if total else 0
            pdf.set_font(pdf._font, "", 9)
            pdf.set_text_color(30, 30, 30)
            pdf.cell(col_w * 0.3, 7, f"  {cls_name}")
            pdf.cell(col_w * 0.2, 7, f"{count:,}", align="C")
            pdf.cell(col_w * 0.25, 7, f"{pct:.1f}%", align="C")
            sev = severity.get(cls_name, "-")
            sev_color = {"无威胁": (40, 167, 69), "高": (220, 53, 69), "中": (255, 193, 7)}
            pdf.set_text_color(*sev_color.get(sev, (100, 100, 100)))
            pdf.cell(col_w * 0.25, 7, sev, align="C")
            pdf.set_text_color(30, 30, 30)
            pdf.ln(6)

    # ---- 置信度分析 ----
    confidences = experiment.get("confidences") or []
    if isinstance(confidences, str):
        try:
            confidences = json.loads(confidences)
        except Exception:
            confidences = []

    if confidences and len(confidences) > 10:
        conf_path = _make_confidence_chart(confidences)
        pdf.add_page()
        pdf.sub_title("置信度分析")
        pdf.image(conf_path, x=pdf.l_margin + 5, w=160)
        os.unlink(conf_path)
        pdf.ln(3)
        pdf.info_row("平均置信度", f"{avg_conf:.2%}")
        pdf.info_row("置信度 ≥ 90%", f"{sum(1 for c in confidences if c >= 0.9) / len(confidences):.1%}")

    # ---- 结论 ----
    pdf.add_page()
    pdf.section_title("检测结论")
    pdf.ln(3)

    if ratio < 0.05:
        verdict = "低风险 — 网络流量以正常通信为主，未发现显著攻击行为。建议保持现有安全策略。"
    elif ratio < 0.3:
        verdict = "中风险 — 检测到一定比例的攻击流量，建议关注高置信度攻击条目并考虑采取响应措施。"
    else:
        verdict = "高风险 — 网络中存在大量攻击流量，建议立即启动应急响应并进行深度排查。"

    pdf.body_text(verdict)
    pdf.ln(6)
    pdf.sub_title("建议措施")
    suggestions = [
        "1. 对高置信度攻击 IP 实施访问控制策略",
        "2. 加强被攻击目标主机的安全加固",
        "3. 定期更新检测模型，保持对新攻击的识别能力",
        "4. 将本报告归档至实验日志，便于后续审计与对比分析",
    ]
    for s in suggestions:
        pdf.body_text(s)

    return pdf.output()


def get_report_bytes(eid: int) -> bytes:
    """通过实验 ID 生成报告"""
    from app.experiment_db import get_experiment_by_id
    exp = get_experiment_by_id(eid)
    if not exp:
        raise ValueError(f"实验 #{eid} 不存在")
    return generate_report(exp)
