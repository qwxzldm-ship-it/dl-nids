"""
PR+ROC曲线合并图: Scan场景 + SSH场景
每个场景: 左PR曲线 右ROC曲线, 四条hidden维度曲线
"""
import json, warnings
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

warnings.filterwarnings("ignore")

BASE = r"D:\Claude  deepseek"
OUT_DIR = BASE + r"\对付指导老师用\figures"
plt.rcParams['font.family'] = 'SimHei'
plt.rcParams['axes.unicode_minus'] = False

HIDDEN_LABELS = ['hidden=32', 'hidden=64', 'hidden=128', 'hidden=256']
COLORS = ['#3498DB', '#2ECC71', '#E67E22', '#E74C3C']
LINE_STYLES = ['--', '-.', '-', '-']


def load_scan_data():
    with open(BASE + r'\超参数实验结果\all_results_v2.json', 'r', encoding='utf-8') as f:
        data = json.load(f)
    key = list(data.keys())[0]  # 隐藏层维度组
    return data[key]


def load_ssh_data():
    with open(BASE + r'\超参数实验结果\ssh_eval_results.json', 'r', encoding='utf-8') as f:
        data = json.load(f)
    return [e for e in data if e['Label'] in ['hidden=32', 'hidden=64', 'hidden=128', 'hidden=256']]


def plot_combined_pr_roc(entries, scenario_name, out_path):
    fig, (ax_pr, ax_roc) = plt.subplots(1, 2, figsize=(13, 5.5))

    for entry, color, ls, label in zip(entries, COLORS, LINE_STYLES, HIDDEN_LABELS):
        thresholds = entry['AllThresholds']
        # 提取各百分位的PR值和ROC值
        precisions = []
        recalls = []
        fprs = []
        tprs = []

        for pct_key in sorted(thresholds.keys()):
            m = thresholds[pct_key]
            precisions.append(m['Precision'])
            recalls.append(m['Recall'])
            fprs.append(m['FPR'])
            tprs.append(m['DetectionRate'])

        # 确保按recall排序
        pts = sorted(zip(recalls, precisions))
        rec_sort = [r for r, _ in pts]
        prec_sort = [p for _, p in pts]

        # 确保按FPR排序
        pts_roc = sorted(zip(fprs, tprs))
        fpr_sort = [f for f, _ in pts_roc]
        tpr_sort = [t for _, t in pts_roc]

        # PR曲线
        ax_pr.plot(rec_sort, prec_sort, color=color, linestyle=ls,
                   linewidth=2, marker='o', markersize=5, label=label)
        # ROC曲线
        ax_roc.plot(fpr_sort, tpr_sort, color=color, linestyle=ls,
                    linewidth=2, marker='s', markersize=5, label=label)

    # PR子图
    ax_pr.set_xlabel('Recall', fontsize=12)
    ax_pr.set_ylabel('Precision', fontsize=12)
    ax_pr.set_title(f'{scenario_name} — PR Curve', fontsize=13, fontweight='bold')
    ax_pr.set_xlim(0, 1.05)
    ax_pr.set_ylim(0, 1.05)
    ax_pr.grid(True, alpha=0.3)
    ax_pr.legend(fontsize=9, loc='lower left')

    # ROC子图
    ax_roc.set_xlabel('False Positive Rate', fontsize=12)
    ax_roc.set_ylabel('True Positive Rate', fontsize=12)
    ax_roc.set_title(f'{scenario_name} — ROC Curve', fontsize=13, fontweight='bold')
    ax_roc.set_xlim(0, 1.05)
    ax_roc.set_ylim(0, 1.05)
    ax_roc.plot([0, 1], [0, 1], 'k--', linewidth=0.8, alpha=0.3, label='Random')
    ax_roc.grid(True, alpha=0.3)
    ax_roc.legend(fontsize=9, loc='lower right')

    fig.suptitle(f'{scenario_name}: PR & ROC Curves (Hidden Dimension Comparison)',
                 fontsize=14, fontweight='bold', y=1.01)
    fig.tight_layout()
    fig.savefig(out_path, dpi=150, bbox_inches='tight')
    plt.close(fig)
    print(f'  → {out_path}')


def main():
    # Scan场景
    scan_entries = load_scan_data()
    print(f'Scan: {len(scan_entries)} hidden dims')
    plot_combined_pr_roc(scan_entries, 'Scan', OUT_DIR + r'\pr_roc_scan_combined.png')

    # SSH场景
    ssh_entries = load_ssh_data()
    print(f'SSH: {len(ssh_entries)} hidden dims')
    plot_combined_pr_roc(ssh_entries, 'SSH Brute Force', OUT_DIR + r'\pr_roc_ssh_combined.png')

    print('\nDone.')


if __name__ == '__main__':
    main()
