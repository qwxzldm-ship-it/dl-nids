"""深度学习 NIDS 检测器 — 双模式：分类（5类输出）+ 重构误差（异常判定）"""
import csv
import json
import math
import time
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import torch

from .model_loader import ModelManager, CLASSIFIER_REGISTRY, CLASS_LABELS

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

MODE_CLASSIFICATION = "classification"
MODE_RECONSTRUCTION = "reconstruction"


class DLDetector:
    """基于深度学习的网络入侵检测器"""

    def __init__(self, model_manager: ModelManager = None):
        self.mm = model_manager or ModelManager()
        self.model: Optional[torch.nn.Module] = None
        self.scaler_info: dict = {}
        self.threshold: Optional[float] = None
        self.model_name: str = ""
        self.input_dim: int = 77
        self.mode: str = MODE_RECONSTRUCTION  # classification | reconstruction
        self.is_classifier: bool = False

    def load_model(self, name: str) -> dict:
        """加载模型，自动识别分类/重构模式"""
        model, scaler_info = self.mm.load(name, DEVICE)
        self.model = model
        self.scaler_info = scaler_info
        self.model_name = name
        self.threshold = scaler_info.get("threshold", None)

        # 自动检测模式：有 classifier 属性且无独立 decoder = 分类器
        self.is_classifier = hasattr(model, "classifier") and not hasattr(model, "decoder")
        self.mode = MODE_CLASSIFICATION if self.is_classifier else MODE_RECONSTRUCTION

        return {
            "name": name,
            "params": model.count_params(),
            "input_dim": scaler_info.get("input_dim", 77),
            "has_scaler": bool(scaler_info),
            "has_threshold": self.threshold is not None,
            "mode": self.mode,
        }

    def use_untrained_model(self, model_type: str, input_dim: int = 77, **kwargs):
        """使用未训练模型（演示用，重构误差模式）"""
        model = self.mm.build_untrained(model_type, input_dim, **kwargs)
        self.mm.register_model(f"untrained_{model_type}", model)
        self.model = model
        self.scaler_info = {}
        self.model_name = f"untrained_{model_type}"
        self.input_dim = input_dim
        self.mode = MODE_RECONSTRUCTION
        self.is_classifier = False

    def preprocess(self, X: np.ndarray) -> np.ndarray:
        """标准化：使用保存的 mean/std，否则用数据自身统计"""
        X = np.nan_to_num(X, nan=0.0, posinf=0.0, neginf=0.0)
        mean = self.scaler_info.get("mean", None)
        std = self.scaler_info.get("std", None)

        if mean is not None and std is not None:
            mean = np.array(mean).flatten()
            std = np.array(std).flatten()
            std[std == 0] = 1.0
            if len(mean) == X.shape[-1]:
                X = (X - mean) / std
            else:
                X = (X - X.mean(axis=0, keepdims=True)) / (X.std(axis=0, keepdims=True) + 1e-8)
        else:
            X = (X - X.mean(axis=0, keepdims=True)) / (X.std(axis=0, keepdims=True) + 1e-8)
        return X

    # ====== 分类模式 ======

    @torch.no_grad()
    def predict_classify(self, X: np.ndarray, batch_size: int = 512) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        """分类预测 → (predicted_class, probabilities[5-dim], confidence)
        返回: preds (N,), probs (N,5), confidences (N,)"""
        self.model.eval()
        self.model.to(DEVICE)
        X_tensor = torch.tensor(X, dtype=torch.float32, device=DEVICE)
        all_preds, all_probs, all_conf = [], [], []
        for i in range(0, len(X_tensor), batch_size):
            batch = X_tensor[i:i + batch_size]
            logits = self.model(batch)
            probs = torch.softmax(logits, dim=1)
            conf, preds = probs.max(dim=1)
            all_preds.append(preds.cpu().numpy())
            all_probs.append(probs.cpu().numpy())
            all_conf.append(conf.cpu().numpy())
        return (
            np.concatenate(all_preds) if all_preds else np.array([]),
            np.concatenate(all_probs) if all_probs else np.array([]),
            np.concatenate(all_conf) if all_conf else np.array([]),
        )

    def _classify_detect(self, X: np.ndarray) -> dict:
        """分类模式检测：输出每流类别+置信度"""
        preds, probs, confidences = self.predict_classify(X)

        # 统计各类别数量
        class_counts = {}
        for i in range(len(CLASS_LABELS)):
            count = int((preds == i).sum())
            class_counts[CLASS_LABELS[i]] = count

        attack_count = sum(class_counts.get(c, 0) for c in CLASS_LABELS[1:])  # 非 Normal
        total = len(preds)

        return {
            "mode": MODE_CLASSIFICATION,
            "predictions": preds.tolist(),
            "probabilities": probs.tolist(),
            "confidences": confidences.tolist(),
            "class_counts": class_counts,
            "class_labels": CLASS_LABELS,
            "avg_confidence": float(np.mean(confidences)) if total > 0 else 0.0,
            "attack_count": attack_count,
            "attack_ratio": round(attack_count / total, 4) if total > 0 else 0.0,
            "normal_ratio": round(class_counts.get("Normal", 0) / total, 4) if total > 0 else 0.0,
        }

    # ====== 重构误差模式 ======

    @torch.no_grad()
    def compute_scores(self, X: np.ndarray, batch_size: int = 512) -> np.ndarray:
        """计算重构误差（MSE）"""
        self.model.eval()
        self.model.to(DEVICE)
        X_tensor = torch.tensor(X, dtype=torch.float32, device=DEVICE)
        scores = np.zeros(len(X_tensor), dtype=np.float32)
        for i in range(0, len(X_tensor), batch_size):
            batch = X_tensor[i:i + batch_size]
            recon = self.model(batch)
            scores[i:i + batch_size] = torch.mean((recon - batch) ** 2, dim=1).cpu().numpy()
        return scores

    def _reconstruct_detect(self, X: np.ndarray, percentile: float = 95.0) -> dict:
        """重构误差模式：百分位阈值判定异常"""
        scores = self.compute_scores(X)

        if self.threshold is not None:
            threshold = self.threshold
        else:
            threshold = float(np.percentile(scores, percentile))

        preds = (scores > threshold).astype(int)

        return {
            "mode": MODE_RECONSTRUCTION,
            "scores": scores.tolist(),
            "predictions": preds.tolist(),
            "threshold": threshold,
            "percentile_used": percentile if self.threshold is None else None,
            "score_stats": {
                "mean": float(np.mean(scores)),
                "std": float(np.std(scores)),
                "min": float(np.min(scores)),
                "max": float(np.max(scores)),
                "p50": float(np.percentile(scores, 50)),
                "p95": float(np.percentile(scores, 95)),
                "p99": float(np.percentile(scores, 99)),
            },
        }

    # ====== 统一入口 ======

    def detect(self, X: np.ndarray, percentile: float = 95.0) -> dict:
        """执行检测，根据模式自动调度"""
        if self.model is None:
            raise RuntimeError("请先加载模型")

        X_pp = self.preprocess(X)

        if self.mode == MODE_CLASSIFICATION:
            result = self._classify_detect(X_pp)
        else:
            result = self._reconstruct_detect(X_pp, percentile)

        result["model_name"] = self.model_name
        result["input_dim"] = self.input_dim
        return result

    # ====== CSV 加载 ======

    @staticmethod
    def load_csv(filepath: str, feature_list: List[str] = None) -> Tuple[np.ndarray, List[str], List[dict]]:
        """加载流特征 CSV"""
        rows = []
        with open(filepath, "r", encoding="utf-8", errors="replace") as f:
            reader = csv.reader(f)
            headers = [h.strip() for h in next(reader)]
            for row in reader:
                if row and len(row) >= len(headers):
                    rows.append(row)

        if feature_list is None:
            # 自动识别：跳过非数值列
            skip_kw = ("label", "timestamp", "flow id", "src ip", "dst ip",
                        "source ip", "destination ip", "port", "protocol",
                        "flow_id", "attack", "category", "class")
            numeric_cols = []
            for j, h in enumerate(headers):
                hl = h.lower().strip()
                if any(kw in hl for kw in skip_kw):
                    continue
                numeric_cols.append(j)

            features = [headers[j] for j in numeric_cols]
        else:
            features = feature_list
            col_idx = {h: i for i, h in enumerate(headers)}
            numeric_cols = [col_idx.get(f, -1) for f in features if f in col_idx]

        X = np.zeros((len(rows), len(features)), dtype=np.float32)
        for j, col in enumerate(numeric_cols):
            if col < 0:
                continue
            for i, row in enumerate(rows):
                try:
                    v = float(row[col])
                    if math.isfinite(v):
                        X[i, j] = v
                except (ValueError, TypeError):
                    pass

        # 提取元信息
        meta = []
        for row in rows:
            item = {}
            for h in headers:
                idx = headers.index(h)
                item[h] = row[idx] if idx < len(row) else ""
            meta.append(item)

        return X, features, meta

    def detect_csv(self, filepath: str, percentile: float = 95.0) -> dict:
        """从 CSV 文件读取、检测并返回完整结果"""
        X, features, meta = self.load_csv(filepath)
        result = self.detect(X, percentile)

        # 添加逐流结果
        flows = []
        meta_keys = ["Source IP", "Destination IP", "Source Port",
                     "Destination Port", "Protocol", "Label",
                     "Flow ID", "Timestamp"]
        for i, m in enumerate(meta):
            flow = {"index": i}
            for k in meta_keys:
                if k in m:
                    flow[k] = m.get(k, "")

            if result["mode"] == MODE_CLASSIFICATION:
                pred_idx = result["predictions"][i]
                flow["predicted_class"] = CLASS_LABELS[pred_idx]
                flow["confidence"] = round(result["confidences"][i], 4)
                # 附上 top-3 概率
                probs = result["probabilities"][i]
                top3_idx = np.argsort(probs)[::-1][:3]
                flow["top3"] = [{"class": CLASS_LABELS[idx], "prob": round(float(probs[idx]), 4)}
                                for idx in top3_idx]
            else:
                flow["score"] = result["scores"][i]
                flow["prediction"] = int(result["predictions"][i])

            flows.append(flow)

        output = {
            **result,
            "total_flows": len(flows),
            "flows": flows[:200],  # 最多返回200条
        }

        if result["mode"] == MODE_RECONSTRUCTION:
            output["anomaly_count"] = int(sum(result["predictions"]))
            output["anomaly_ratio"] = float(np.mean(result["predictions"]))

        return output
