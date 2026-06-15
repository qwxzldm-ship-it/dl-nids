"""深度学习网络入侵检测系统 — Flask 主应用（含角色认证）"""
import io
import os
import json
import time
import tempfile
import logging
from datetime import datetime
from pathlib import Path

import numpy as np
from flask import Flask, render_template, jsonify, request, redirect, url_for, session, flash, send_file
from flask_socketio import SocketIO
from werkzeug.utils import secure_filename

from app.modules.deep_detection.detector import DLDetector, MODE_CLASSIFICATION, CLASS_LABELS
from app.modules.deep_detection.model_loader import ModelManager
from app.experiment_db import save_experiment, get_experiments, get_experiment_by_id, delete_experiment, get_stats
from app.model_registry import register_model, is_enabled, set_enabled, delete_entry, list_all, get_entry
from app.report_generator import generate_report, get_report_bytes
from app.auth import (
    register_user, login_user, logout_user, get_current_user,
    is_logged_in, is_admin, login_required, admin_required,
    list_users, get_user_by_id, get_user_stats, reset_password, delete_user,
)

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger(__name__)

app = Flask(__name__)
app.config["SECRET_KEY"] = os.urandom(24)
app.config["MAX_CONTENT_LENGTH"] = 200 * 1024 * 1024
socketio = SocketIO(app, cors_allowed_origins="*")

DATA_DIR = Path("data")
DATA_DIR.mkdir(exist_ok=True)
MODELS_DIR = Path("models")
MODELS_DIR.mkdir(exist_ok=True)

model_manager = ModelManager(str(MODELS_DIR))
detector = DLDetector(model_manager)

system_state = {
    "model_loaded": False,
    "model_name": "",
    "model_info": {},
    "mode": "reconstruction",
    "last_detection": None,
    "detection_history": [],
    "total_detections": 0,
}

ALLOWED_EXTENSIONS = {"csv", "npz", "pt"}


def allowed_file(filename, ext_set=None):
    ext_set = ext_set or ALLOWED_EXTENSIONS
    return "." in filename and filename.rsplit(".", 1)[1].lower() in ext_set


# ====================== 认证路由（无需登录） ======================

@app.route("/")
def index():
    if is_logged_in():
        if is_admin():
            return redirect(url_for("admin_dashboard"))
        return redirect(url_for("user_detection"))
    return redirect(url_for("login_page"))


@app.route("/login")
def login_page():
    if is_logged_in():
        return redirect(url_for("index"))
    return render_template("login.html")


@app.route("/register")
def register_page():
    if is_logged_in():
        return redirect(url_for("index"))
    return render_template("register.html")


@app.route("/api/auth/login", methods=["POST"])
def api_login():
    data = request.get_json() or {}
    username = data.get("username", "")
    password = data.get("password", "")
    ok, msg, role = login_user(username, password)
    if ok:
        return jsonify({"success": True, "message": msg, "role": role,
                        "redirect": url_for("admin_dashboard") if role == "admin" else url_for("user_detection")})
    return jsonify({"success": False, "message": msg}), 401


@app.route("/api/auth/register", methods=["POST"])
def api_register():
    data = request.get_json() or {}
    username = data.get("username", "")
    password = data.get("password", "")
    role = data.get("role", "user")
    if role == "admin":
        # 仅已有管理员可创建新管理员
        if not is_admin():
            role = "user"
    ok, msg = register_user(username, password, role)
    return jsonify({"success": ok, "message": msg}), (200 if ok else 400)


@app.route("/api/auth/logout", methods=["POST"])
def api_logout():
    logout_user()
    return jsonify({"success": True})


# ====================== 用户端页面 ======================

@app.route("/user/detection")
@login_required
def user_detection():
    user = get_current_user()
    # 只显示已启用的模型
    available = [m for m in model_manager.list_available() if is_enabled(m)]
    return render_template("user/detection.html", models=available, user=user, state=system_state)


# ====================== 管理端页面 ======================

@app.route("/admin/dashboard")
@admin_required
def admin_dashboard():
    user = get_current_user()
    return render_template("admin/dashboard.html", user=user)


@app.route("/admin/experiments")
@admin_required
def admin_experiments():
    user = get_current_user()
    return render_template("admin/experiments.html", user=user)


@app.route("/admin/models")
@admin_required
def admin_models():
    user = get_current_user()
    return render_template("admin/models.html", user=user)


# ====================== 用户 API ======================

@app.route("/api/user/status")
@login_required
def api_user_status():
    return jsonify({"user": get_current_user(), "system": system_state})


@app.route("/api/user/models")
@login_required
def api_user_models():
    """用户端：只返回已启用的模型"""
    available = model_manager.list_available()
    enabled_models = [m for m in available if is_enabled(m)]
    return jsonify({
        "available": enabled_models,
        "loaded": system_state["model_name"],
        "model_loaded": system_state["model_loaded"],
        "mode": system_state["mode"],
    })


@app.route("/api/user/models/load", methods=["POST"])
@login_required
def api_user_load_model():
    """用户端加载模型（仅允许已启用的模型）"""
    data = request.get_json() or {}
    name = data.get("name", "")
    if not name:
        return jsonify({"success": False, "error": "请指定模型名称"}), 400
    if not is_enabled(name):
        return jsonify({"success": False, "error": "该模型已被管理员禁用"}), 403
    try:
        info = detector.load_model(name)
        model_info = model_manager.get_model_info(name)
        register_model(name, model_info)
        system_state["model_loaded"] = True
        system_state["model_name"] = name
        system_state["model_info"] = info
        system_state["mode"] = info.get("mode", "reconstruction")
        return jsonify({"success": True, "info": info})
    except Exception as e:
        return jsonify({"success": False, "error": str(e)}), 400


@app.route("/api/user/detect", methods=["POST"])
@login_required
def api_user_detect():
    """用户端检测"""
    if not system_state["model_loaded"]:
        return jsonify({"success": False, "error": "请先加载模型"}), 400

    if "file" not in request.files:
        return jsonify({"success": False, "error": "请上传 CSV 文件"}), 400

    file = request.files["file"]
    if file.filename == "" or not allowed_file(file.filename, {"csv", "npz"}):
        return jsonify({"success": False, "error": "仅支持 CSV/NPZ 文件"}), 400

    percentile = float(request.form.get("percentile", 95))
    user = get_current_user()
    experiment_name = request.form.get("experiment_name",
                                       f"{user['username']}_{time.strftime('%m%d_%H%M')}")

    try:
        suffix = Path(secure_filename(file.filename)).suffix
        with tempfile.NamedTemporaryFile(delete=False, suffix=suffix, dir=DATA_DIR) as tmp:
            file.save(tmp.name)
            tmp_path = tmp.name

        t0 = time.time()
        result = detector.detect_csv(tmp_path, percentile)
        elapsed = time.time() - t0

        result["elapsed"] = round(elapsed, 2)
        result["model"] = system_state["model_name"]
        result["filename"] = file.filename

        # 更新系统状态
        last_info = _build_detection_record(result, file.filename, elapsed)
        system_state["last_detection"] = last_info
        system_state["total_detections"] += 1
        system_state["detection_history"].append(last_info)
        if len(system_state["detection_history"]) > 200:
            system_state["detection_history"] = system_state["detection_history"][-200:]

        # 保存到实验日志
        try:
            exp_data = {
                "experiment_name": experiment_name,
                "operator_name": user["username"],
                "model_name": system_state["model_name"],
                "model_type": system_state["model_info"].get("model_type", ""),
                "model_params": system_state["model_info"].get("params", 0),
                "mode": result["mode"],
                "filename": file.filename,
                "total_flows": result["total_flows"],
                "class_counts": result.get("class_counts", {}),
                "avg_confidence": result.get("avg_confidence", 0),
                "attack_count": result.get("attack_count", 0),
                "attack_ratio": result.get("attack_ratio", 0),
                "elapsed_seconds": elapsed,
                "config_json": {"percentile": percentile},
                "result_summary": _extract_summary(result),
                "notes": request.form.get("notes", ""),
            }
            exp_id = save_experiment(exp_data)
            socketio.emit("experiment_saved", {"id": exp_id, "name": experiment_name})
        except Exception as e:
            logger.warning(f"保存实验记录失败: {e}")

        socketio.emit("detection_complete", last_info)

        # 告警通知：攻击占比 > 5% 时推送
        attack_ratio = result.get("attack_ratio", 0)
        if attack_ratio > 0.05:
            atk_types = result.get("class_counts", {})
            top_attack = sorted(
                [(k, v) for k, v in atk_types.items() if k != "Normal"],
                key=lambda x: x[1], reverse=True,
            )
            socketio.emit("alert_notification", {
                "title": "⚠ 检测到网络攻击",
                "body": f"攻击占比 {attack_ratio:.1%}，共 {result.get('attack_count', 0)} 条攻击流",
                "attack_ratio": round(attack_ratio * 100, 1),
                "top_attacks": [{"type": t, "count": c} for t, c in top_attack[:3]],
                "confidence": round(result.get("avg_confidence", 0) * 100, 1),
                "model": system_state["model_name"],
                "timestamp": time.strftime("%H:%M:%S"),
            })

        try:
            os.unlink(tmp_path)
        except OSError:
            pass

        return jsonify({"success": True, **result})

    except Exception as e:
        logger.error(f"检测失败: {e}")
        return jsonify({"success": False, "error": str(e)}), 500


# ====================== 管理员 API ======================

@app.route("/api/admin/stats")
@admin_required
def api_admin_stats():
    """管理员仪表盘统计"""
    stats = get_stats()
    stats["total_models"] = len(model_manager.list_available())
    stats["enabled_models"] = len([m for m in model_manager.list_available() if is_enabled(m)])
    stats["total_users"] = _count_users()
    return jsonify(stats)


@app.route("/api/admin/models")
@admin_required
def api_admin_models():
    """管理员模型管理"""
    registry = list_all()
    available = model_manager.list_available()
    models_list = []
    for name in available:
        entry = registry["models"].get(name, {})
        info = model_manager.get_model_info(name)
        models_list.append({
            "name": name,
            "enabled": entry.get("enabled", True),
            "model_type": entry.get("model_type") or info.get("model_type", ""),
            "class_name": info.get("class_name", ""),
            "num_params": entry.get("num_params") or info.get("file_size", 0),
            "file_size": info.get("file_size", 0),
            "input_dim": info.get("input_dim", 77),
            "num_classes": info.get("num_classes", 5),
            "is_classifier": info.get("is_classifier", False),
            "registered_at": entry.get("registered_at", ""),
            "notes": entry.get("notes", ""),
        })
    return jsonify({"models": models_list})


@app.route("/api/admin/models/upload", methods=["POST"])
@admin_required
def api_admin_upload():
    if "file" not in request.files:
        return jsonify({"success": False, "error": "请上传 .pt 模型文件"}), 400
    file = request.files["file"]
    if file.filename == "" or not file.filename.endswith(".pt"):
        return jsonify({"success": False, "error": "仅支持 .pt 文件"}), 400
    try:
        filename = secure_filename(file.filename)
        file.save(str(MODELS_DIR / filename))
        name = filename.replace(".pt", "")
        info = model_manager.get_model_info(name)
        register_model(name, info)
        socketio.emit("models_updated", {"action": "upload", "name": name})
        return jsonify({"success": True, "name": name, "filename": filename, "info": info})
    except Exception as e:
        return jsonify({"success": False, "error": str(e)}), 500


@app.route("/api/admin/models/<name>/toggle", methods=["PUT"])
@admin_required
def api_admin_toggle(name):
    data = request.get_json() or {}
    enabled = data.get("enabled", True)
    set_enabled(name, enabled)
    # 如果当前加载的模型被禁用，卸载它
    if not enabled and system_state["model_name"] == name:
        detector.model = None
        system_state["model_loaded"] = False
        system_state["model_name"] = ""
        system_state["mode"] = "reconstruction"
    socketio.emit("models_updated", {"action": "toggle", "name": name, "enabled": enabled})
    return jsonify({"success": True, "name": name, "enabled": enabled})


@app.route("/api/admin/models/<name>", methods=["DELETE"])
@admin_required
def api_admin_delete_model(name):
    model_path = MODELS_DIR / f"{name}.pt"
    if model_path.exists():
        os.remove(model_path)
    delete_entry(name)
    if system_state["model_name"] == name:
        detector.model = None
        system_state["model_loaded"] = False
        system_state["model_name"] = ""
        system_state["mode"] = "reconstruction"
    socketio.emit("models_updated", {"action": "delete", "name": name})
    return jsonify({"success": True, "name": name})


@app.route("/api/admin/experiments")
@admin_required
def api_admin_experiments():
    limit = request.args.get("limit", 50, type=int)
    offset = request.args.get("offset", 0, type=int)
    model_name = request.args.get("model", "")
    operator = request.args.get("operator", "")
    search = request.args.get("search", "")
    results, total = get_experiments(
        limit=min(limit, 200), offset=offset,
        model_name=model_name, operator=operator, search=search,
    )
    return jsonify({"experiments": results, "total": total, "limit": limit, "offset": offset})


@app.route("/api/admin/experiments/<int:eid>")
@admin_required
def api_admin_experiment_detail(eid):
    exp = get_experiment_by_id(eid)
    if exp is None:
        return jsonify({"success": False, "error": "实验不存在"}), 404
    return jsonify({"success": True, "experiment": exp})


@app.route("/api/admin/experiments/<int:eid>", methods=["DELETE"])
@admin_required
def api_admin_experiment_delete(eid):
    ok = delete_experiment(eid)
    if not ok:
        return jsonify({"success": False, "error": "实验不存在"}), 404
    return jsonify({"success": True})


@app.route("/api/experiments/<int:eid>/report")
@login_required
def api_experiment_report(eid):
    """下载检测报告 PDF"""
    try:
        pdf_bytes = get_report_bytes(eid)
        exp = get_experiment_by_id(eid)
        filename = f"DL-NIDS_Report_{exp['experiment_name']}_{datetime.now().strftime('%Y%m%d')}.pdf"
        return send_file(
            io.BytesIO(pdf_bytes),
            mimetype="application/pdf",
            as_attachment=True,
            download_name=filename,
        )
    except ValueError as e:
        return jsonify({"success": False, "error": str(e)}), 404
    except Exception as e:
        logger.error(f"生成报告失败: {e}")
        return jsonify({"success": False, "error": str(e)}), 500


@app.route("/api/user/detect/report", methods=["POST"])
@login_required
def api_user_detect_report():
    """用户端：根据当前检测结果直接生成并下载 PDF 报告"""
    data = request.get_json(silent=True) or {}
    result_data = data.get("result") or data
    if not result_data or not result_data.get("total_flows"):
        return jsonify({"success": False, "error": "请提供检测结果数据"}), 400

    try:
        user = get_current_user() or {}
        exp = {
            "experiment_name": data.get("experiment_name", "即时报告"),
            "operator_name": user.get("username", ""),
            "model_name": system_state.get("model_name", ""),
            "model_type": system_state.get("model_info", {}).get("model_type", ""),
            "mode": result_data.get("mode", "classification"),
            "filename": result_data.get("filename", ""),
            "total_flows": result_data.get("total_flows", 0),
            "attack_count": result_data.get("attack_count", 0),
            "attack_ratio": result_data.get("attack_ratio", 0),
            "avg_confidence": result_data.get("avg_confidence", 0),
            "elapsed_seconds": result_data.get("elapsed", 0),
            "class_counts": result_data.get("class_counts", {}),
            "confidences": result_data.get("confidences", []),
            "created_at": datetime.now().isoformat(),
        }
        pdf_bytes = generate_report(exp)
        dl_name = f"DL-NIDS_Report_{datetime.now().strftime('%Y%m%d_%H%M%S')}.pdf"
        return send_file(
            io.BytesIO(pdf_bytes),
            mimetype="application/pdf",
            as_attachment=True,
            download_name=dl_name,
        )
    except Exception as e:
        logger.error(f"生成即时报告失败: {e}")
        return jsonify({"success": False, "error": str(e)}), 500


@app.route("/admin/users")
@admin_required
def admin_users():
    user = get_current_user()
    return render_template("admin/users.html", user=user)


@app.route("/api/admin/users")
@admin_required
def api_admin_list_users():
    users = list_users()
    # 附加每个用户的实验统计
    for u in users:
        u.update(get_user_stats(u["id"]))
    return jsonify({"users": users})


@app.route("/api/admin/users/<int:uid>")
@admin_required
def api_admin_user_detail(uid):
    u = get_user_by_id(uid)
    if not u:
        return jsonify({"success": False, "error": "用户不存在"}), 404
    u.update(get_user_stats(uid))
    return jsonify({"success": True, "user": u})


@app.route("/api/admin/users/<int:uid>/reset-password", methods=["PUT"])
@admin_required
def api_admin_reset_password(uid):
    data = request.get_json() or {}
    new_pw = data.get("password", "")
    if not new_pw:
        return jsonify({"success": False, "error": "请输入新密码"}), 400
    ok, msg = reset_password(uid, new_pw)
    if ok:
        return jsonify({"success": True, "message": msg})
    return jsonify({"success": False, "error": msg}), 400


@app.route("/api/admin/users/<int:uid>", methods=["DELETE"])
@admin_required
def api_admin_delete_user(uid):
    ok, msg = delete_user(uid)
    if ok:
        return jsonify({"success": True, "message": msg})
    return jsonify({"success": False, "error": msg}), 400


# ====================== 兼容旧路由（重定向） ======================

@app.route("/detection")
def legacy_detection():
    return redirect(url_for("user_detection"))


# ====================== Socket.IO ======================

@socketio.on("connect")
def handle_connect():
    logger.info(f"客户端连接: {request.sid}")
    socketio.emit("status", system_state)


@socketio.on("disconnect")
def handle_disconnect():
    logger.info(f"客户端断开: {request.sid}")


# ====================== 辅助函数 ======================

def _build_detection_record(result, filename, elapsed):
    if result["mode"] == MODE_CLASSIFICATION:
        return {
            "filename": filename,
            "total_flows": result["total_flows"],
            "attack_count": result.get("attack_count", 0),
            "attack_ratio": result.get("attack_ratio", 0),
            "avg_confidence": result.get("avg_confidence", 0),
            "class_counts": result.get("class_counts", {}),
            "elapsed": elapsed,
            "mode": MODE_CLASSIFICATION,
            "timestamp": time.strftime("%Y-%m-%d %H:%M:%S"),
        }
    else:
        return {
            "filename": filename,
            "total_flows": result["total_flows"],
            "anomaly_count": result.get("anomaly_count", 0),
            "anomaly_ratio": result.get("anomaly_ratio", 0),
            "elapsed": elapsed,
            "mode": "reconstruction",
            "timestamp": time.strftime("%Y-%m-%d %H:%M:%S"),
        }


def _extract_summary(result):
    return {k: result.get(k) for k in ("class_counts", "avg_confidence",
            "attack_count", "attack_ratio") if k in result}


def _count_users():
    import sqlite3
    try:
        conn = sqlite3.connect(str(Path("data/auth.db")))
        cnt = conn.execute("SELECT COUNT(*) FROM users").fetchone()[0]
        conn.close()
        return cnt
    except Exception:
        return 0


if __name__ == "__main__":
    logger.info("深度学习 NIDS 系统启动（含角色认证）...")
    socketio.run(app, host="0.0.0.0", port=5000, debug=True)
