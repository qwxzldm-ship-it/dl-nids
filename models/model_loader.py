"""PyTorch 模型加载器：分类器 (CNN1D/AEClassifier/LSTM) + 自编码器 (AE/LSTM-AE/CNN-AE)"""
import json
from pathlib import Path
from typing import Dict, Optional, Tuple

import numpy as np
import torch
import torch.nn as nn


# ====================== 自编码器（演示/未训练模式） ======================

class AE(nn.Module):
    """全连接自编码器：重构误差 → 异常检测"""
    def __init__(self, input_dim: int, hidden: int = 64, bottleneck: int = 16, depth: int = 1):
        super().__init__()
        layers = []
        in_dim = input_dim
        for i in range(depth):
            out_dim = max(bottleneck, hidden // (2 ** (depth - 1 - i)))
            layers.append(nn.Linear(in_dim, out_dim))
            layers.append(nn.ReLU())
            in_dim = out_dim
        layers.append(nn.Linear(in_dim, bottleneck))
        self.encoder = nn.Sequential(*layers)

        dec_layers = []
        in_dim = bottleneck
        for i in range(depth):
            out_dim = max(bottleneck, hidden // (2 ** i))
            dec_layers.append(nn.Linear(in_dim, out_dim))
            dec_layers.append(nn.ReLU())
            in_dim = out_dim
        dec_layers.append(nn.Linear(in_dim, input_dim))
        self.decoder = nn.Sequential(*dec_layers)

    def forward(self, x):
        return self.decoder(self.encoder(x))

    def count_params(self):
        return sum(p.numel() for p in self.parameters() if p.requires_grad)


class LSTMAE(nn.Module):
    """LSTM 自编码器：序列重构 → 异常检测"""
    def __init__(self, input_dim: int, hidden_dim: int = 256, num_layers: int = 1):
        super().__init__()
        self.lstm_enc = nn.LSTM(input_dim, hidden_dim, num_layers, batch_first=True)
        self.lstm_dec = nn.LSTM(hidden_dim, hidden_dim, num_layers, batch_first=True)
        self.fc_out = nn.Linear(hidden_dim, input_dim)

    def forward(self, x):
        if x.dim() == 2:
            x = x.unsqueeze(1)
        _, (h_n, _) = self.lstm_enc(x)
        h_rep = h_n[-1].unsqueeze(1).repeat(1, x.size(1), 1)
        out, _ = self.lstm_dec(h_rep)
        return self.fc_out(out).squeeze(1)

    def count_params(self):
        return sum(p.numel() for p in self.parameters() if p.requires_grad)


class CNN_AE(nn.Module):
    """一维卷积自编码器：重构误差 → 异常检测"""
    def __init__(self, input_dim: int, hidden: int = 64):
        super().__init__()
        self.encoder = nn.Sequential(
            nn.Conv1d(1, 16, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.MaxPool1d(2),
            nn.Conv1d(16, 32, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.MaxPool1d(2),
        )
        self.decoder = nn.Sequential(
            nn.ConvTranspose1d(32, 16, kernel_size=2, stride=2),
            nn.ReLU(),
            nn.ConvTranspose1d(16, 1, kernel_size=2, stride=2),
        )
        self.input_dim = input_dim

    def forward(self, x):
        if x.dim() == 2:
            x = x.unsqueeze(1)
        encoded = self.encoder(x)
        decoded = self.decoder(encoded)
        target_len = self.input_dim
        if decoded.shape[-1] > target_len:
            decoded = decoded[:, :, :target_len]
        elif decoded.shape[-1] < target_len:
            pad = torch.zeros(decoded.shape[0], decoded.shape[1],
                              target_len - decoded.shape[-1], device=decoded.device)
            decoded = torch.cat([decoded, pad], dim=-1)
        return decoded.squeeze(1)

    def count_params(self):
        return sum(p.numel() for p in self.parameters() if p.requires_grad)


# ====================== 分类器（训练模型，5分类输出） ======================

class CNN1DClassifier(nn.Module):
    """一维卷积分类器：77维 → Conv1d×3 → FC → 5类
    对应检查点 model_type: "CNN-AE"
    参数量 ~12,549"""
    def __init__(self, input_dim=77, num_classes=5, hidden=64):
        super().__init__()
        self.conv = nn.Sequential(
            nn.Conv1d(1, 16, kernel_size=3, padding=1),
            nn.BatchNorm1d(16),
            nn.ReLU(),
            nn.Conv1d(16, 32, kernel_size=3, padding=1),
            nn.BatchNorm1d(32),
            nn.ReLU(),
            nn.Conv1d(32, 64, kernel_size=3, padding=1),
            nn.BatchNorm1d(64),
            nn.ReLU(),
        )
        self.pool = nn.AdaptiveAvgPool1d(1)
        self.classifier = nn.Sequential(
            nn.Linear(64, hidden),
            nn.ReLU(),
            nn.Dropout(0.3),
            nn.Linear(hidden, num_classes),
        )

    def forward(self, x):
        if x.dim() == 2:
            x = x.unsqueeze(1)
        x = self.conv(x)
        x = self.pool(x).squeeze(-1)
        return self.classifier(x)

    def count_params(self):
        return sum(p.numel() for p in self.parameters() if p.requires_grad)


class AEEncoder(nn.Module):
    """AE 子模块：编码器 + 解码器
    与训练脚本 train_three_models.py 中的 AEEncoder 结构完全一致
    state_dict 键名: encoder.0.weight, encoder.0.bias, ..., decoder.0.weight, ..."""
    def __init__(self, input_dim=77, hidden=64, bottleneck=16, depth=1):
        super().__init__()
        layers = []
        in_dim = input_dim
        for i in range(depth):
            out_dim = max(bottleneck, hidden // (2 ** (depth - 1 - i)))
            layers.append(nn.Linear(in_dim, out_dim))
            layers.append(nn.ReLU())
            in_dim = out_dim
        layers.append(nn.Linear(in_dim, bottleneck))
        self.encoder = nn.Sequential(*layers)

        dec_layers = [nn.Linear(bottleneck, hidden), nn.ReLU()]
        for i in range(depth - 1):
            dec_layers.append(nn.Linear(hidden, hidden))
            dec_layers.append(nn.ReLU())
        dec_layers.append(nn.Linear(hidden, input_dim))
        self.decoder = nn.Sequential(*dec_layers)

    def forward(self, x):
        return self.decoder(self.encoder(x))

    def encode(self, x):
        return self.encoder(x)


class AEClassifier(nn.Module):
    """AE 编码器 + 分类头：77→64→16(瓶颈) → FC → 5类
    对应检查点 model_type: "AE"
    两阶段训练：无监督预训练 AE + 有监督微调全模型
    参数量 ~13,538
    state_dict 键名: ae.encoder.0.weight, ae.decoder.0.weight, classifier.0.weight, ..."""
    def __init__(self, input_dim=77, hidden=64, bottleneck=16, depth=1, num_classes=5):
        super().__init__()
        self.ae = AEEncoder(input_dim, hidden, bottleneck, depth)
        self.classifier = nn.Sequential(
            nn.Linear(bottleneck, hidden),
            nn.ReLU(),
            nn.Dropout(0.3),
            nn.Linear(hidden, num_classes),
        )

    def forward(self, x):
        """分类前向传播"""
        features = self.ae.encode(x)
        return self.classifier(features)

    def reconstruct(self, x):
        """重构（用于演示模式切换）"""
        return self.ae(x)

    def count_params(self):
        return sum(p.numel() for p in self.parameters() if p.requires_grad)


class LSTMClassifier(nn.Module):
    """双向 LSTM 分类器：77维 → BiLSTM(hidden=128,layers=2) → FC → 5类
    对应检查点 model_type: "LSTM-AE"
    参数量 ~640,773"""
    def __init__(self, input_dim=77, hidden_dim=128, num_layers=2,
                 bidirectional=True, num_classes=5):
        super().__init__()
        self.hidden_dim = hidden_dim
        self.num_layers = num_layers
        self.bidirectional = bidirectional
        self.num_directions = 2 if bidirectional else 1

        self.lstm = nn.LSTM(
            input_dim, hidden_dim, num_layers,
            batch_first=True,
            dropout=0.3 if num_layers > 1 else 0.0,
            bidirectional=bidirectional,
        )
        lstm_out = hidden_dim * self.num_directions
        self.classifier = nn.Sequential(
            nn.Linear(lstm_out, hidden_dim),
            nn.ReLU(),
            nn.Dropout(0.3),
            nn.Linear(hidden_dim, num_classes),
        )

    def forward(self, x):
        if x.dim() == 2:
            x = x.unsqueeze(1)  # (B, 77) → (B, 1, 77)
        out, (h_n, _) = self.lstm(x)
        # 取最后一层双向隐状态拼接
        if self.bidirectional:
            last = torch.cat([h_n[-2], h_n[-1]], dim=-1)
        else:
            last = h_n[-1]
        return self.classifier(last)

    def count_params(self):
        return sum(p.numel() for p in self.parameters() if p.requires_grad)


# ====================== 注册表 ======================

# 自编码器（演示/重构误差模式）
MODEL_REGISTRY = {
    "AE": AE,
    "LSTM-AE": LSTMAE,
    "CNN-AE": CNN_AE,
}

# 分类器（训练模型，5分类输出）
CLASSIFIER_REGISTRY = {
    "CNN-AE": CNN1DClassifier,       # checkpoint model_type → 实际分类器
    "AE": AEClassifier,
    "LSTM-AE": LSTMClassifier,
}

CLASS_LABELS = ["Normal", "DoS", "DDoS", "Bot", "Web Attack"]


# ====================== 模型管理器 ======================

class ModelManager:
    def __init__(self, models_dir: str = "models"):
        self.models_dir = Path(models_dir)
        self.models_dir.mkdir(parents=True, exist_ok=True)
        self.loaded: Dict[str, Tuple[nn.Module, dict]] = {}

    def list_available(self) -> list:
        """列出已保存的模型"""
        available = []
        for p in self.models_dir.glob("*.pt"):
            # 排除临时文件和未训练模型
            if p.stem.startswith("untrained_"):
                continue
            available.append(p.stem)
        return available

    def load(self, name: str, device: str = "cpu") -> Tuple[nn.Module, dict]:
        """加载模型和标准化参数，返回 (model, scaler_info)"""
        if name in self.loaded:
            return self.loaded[name]

        model_path = self.models_dir / f"{name}.pt"
        if not model_path.exists():
            raise FileNotFoundError(f"模型文件不存在: {model_path}")

        checkpoint = torch.load(model_path, map_location=device, weights_only=False)
        cfg = checkpoint.get("config", {})
        model_type = cfg.get("model_type", "AE")
        input_dim = cfg.get("input_dim", 77)

        # 优先查分类器注册表（训练模型）
        model_cls = CLASSIFIER_REGISTRY.get(model_type) or MODEL_REGISTRY.get(model_type)
        if model_cls is None:
            raise ValueError(f"未知模型类型: {model_type}")

        kwargs = {k: v for k, v in cfg.items() if k not in ("model_type", "input_dim")}
        model = model_cls(input_dim=input_dim, **kwargs)
        model.load_state_dict(checkpoint.get("weights", checkpoint.get("model_state_dict", {})))
        model.eval()
        model.to(device)

        scaler_info = checkpoint.get("scaler", {})
        self.loaded[name] = (model, scaler_info)
        return self.loaded[name]

    def register_model(self, name: str, model: nn.Module, scaler_info: dict = None):
        """直接注册一个在内存中的模型"""
        self.loaded[name] = (model, scaler_info or {})

    def save(self, name: str, model: nn.Module, config: dict, scaler_info: dict = None):
        """保存模型"""
        checkpoint = {
            "config": config,
            "weights": model.state_dict(),
            "scaler": scaler_info or {},
        }
        torch.save(checkpoint, self.models_dir / f"{name}.pt")

    @staticmethod
    def build_untrained(model_type: str, input_dim: int = 77, **kwargs):
        """构建未训练模型（用于演示/测试，仅自编码器）"""
        model_cls = MODEL_REGISTRY.get(model_type)
        if model_cls is None:
            raise ValueError(f"未知模型类型: {model_type}")
        model = model_cls(input_dim=input_dim, **kwargs)
        model.eval()
        return model

    def get_model_info(self, name: str) -> dict:
        """获取模型文件的元信息（不加载权重）"""
        model_path = self.models_dir / f"{name}.pt"
        if not model_path.exists():
            return {}
        checkpoint = torch.load(model_path, map_location="cpu", weights_only=False)
        cfg = checkpoint.get("config", {})
        scaler = checkpoint.get("scaler", {})
        # 通过注册表推断实际类
        model_type = cfg.get("model_type", "")
        real_cls = CLASSIFIER_REGISTRY.get(model_type) or MODEL_REGISTRY.get(model_type)
        return {
            "model_type": model_type,
            "input_dim": cfg.get("input_dim", 77),
            "num_classes": cfg.get("num_classes", 5),
            "has_scaler": bool(scaler),
            "file_size": model_path.stat().st_size,
            "is_classifier": model_type in CLASSIFIER_REGISTRY,
            "class_name": real_cls.__name__ if real_cls else "Unknown",
        }
