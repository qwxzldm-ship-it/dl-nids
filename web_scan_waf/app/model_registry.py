"""模型注册表 — JSON 文件管理模型启用/禁用状态"""
import json
import os
from datetime import datetime
from pathlib import Path
from typing import Optional


REGISTRY_PATH = Path("data/model_registry.json")


def _load_registry() -> dict:
    """加载注册表"""
    if REGISTRY_PATH.exists():
        try:
            with open(REGISTRY_PATH, "r", encoding="utf-8") as f:
                return json.load(f)
        except (json.JSONDecodeError, OSError):
            pass
    return {"models": {}}


def _save_registry(registry: dict):
    """保存注册表"""
    REGISTRY_PATH.parent.mkdir(parents=True, exist_ok=True)
    with open(REGISTRY_PATH, "w", encoding="utf-8") as f:
        json.dump(registry, f, indent=2, ensure_ascii=False)


def register_model(name: str, info: dict = None):
    """注册模型（新模型首次加载时调用）"""
    registry = _load_registry()
    if name not in registry["models"]:
        registry["models"][name] = {
            "enabled": True,
            "registered_at": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
            "file_size": 0,
            "model_type": "",
            "num_params": 0,
            "input_dim": 77,
            "num_classes": 5,
            "notes": "",
        }
    if info:
        entry = registry["models"][name]
        for k in ("file_size", "model_type", "num_params", "input_dim",
                   "num_classes", "notes"):
            if k in info and info[k] is not None:
                entry[k] = info[k]
    _save_registry(registry)


def is_enabled(name: str) -> bool:
    """检查模型是否启用"""
    registry = _load_registry()
    entry = registry["models"].get(name)
    if entry is None:
        return True  # 未注册的模型默认启用
    return entry.get("enabled", True)


def set_enabled(name: str, enabled: bool):
    """设置模型启用/禁用"""
    registry = _load_registry()
    if name not in registry["models"]:
        # 自动注册
        registry["models"][name] = {
            "enabled": True,
            "registered_at": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
            "file_size": 0, "model_type": "", "num_params": 0,
            "input_dim": 77, "num_classes": 5, "notes": "",
        }
    registry["models"][name]["enabled"] = enabled
    _save_registry(registry)


def delete_entry(name: str):
    """删除注册表条目"""
    registry = _load_registry()
    registry["models"].pop(name, None)
    _save_registry(registry)


def list_all() -> dict:
    """列出所有模型（管理员视图）"""
    return _load_registry()


def list_enabled() -> list:
    """列出已启用的模型名"""
    registry = _load_registry()
    return [name for name, entry in registry["models"].items()
            if entry.get("enabled", True)]


def get_entry(name: str) -> Optional[dict]:
    """获取单个模型条目"""
    registry = _load_registry()
    return registry["models"].get(name)
