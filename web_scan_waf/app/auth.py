"""用户认证模块 — 注册/登录/登出/角色管理"""
import sqlite3
import hashlib
import secrets
from functools import wraps
from pathlib import Path
from flask import session, redirect, url_for, flash

DB_PATH = Path("data/auth.db")


def _get_conn():
    DB_PATH.parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(str(DB_PATH))
    conn.row_factory = sqlite3.Row
    return conn


def init_auth_db():
    """初始化用户表"""
    conn = _get_conn()
    conn.execute("""
        CREATE TABLE IF NOT EXISTS users (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            username TEXT UNIQUE NOT NULL,
            password_hash TEXT NOT NULL,
            role TEXT NOT NULL DEFAULT 'user',
            created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
        )
    """)
    # 确保默认管理员存在
    existing = conn.execute("SELECT id FROM users WHERE username = ?", ("admin",)).fetchone()
    if not existing:
        _create_user(conn, "admin", "admin123", "admin")
    conn.commit()
    conn.close()


def _hash_password(password: str) -> str:
    """SHA-256 + 随机盐"""
    salt = secrets.token_hex(16)
    h = hashlib.sha256((password + salt).encode()).hexdigest()
    return f"{salt}:{h}"


def _verify_password(password: str, stored: str) -> bool:
    salt, h = stored.split(":", 1)
    return hashlib.sha256((password + salt).encode()).hexdigest() == h


def _create_user(conn, username: str, password: str, role: str = "user"):
    conn.execute(
        "INSERT INTO users (username, password_hash, role) VALUES (?, ?, ?)",
        (username, _hash_password(password), role),
    )


def register_user(username: str, password: str, role: str = "user") -> tuple:
    """注册。返回 (success, message)"""
    username = username.strip()
    if len(username) < 3:
        return False, "用户名至少3个字符"
    if len(password) < 6:
        return False, "密码至少6个字符"
    if role not in ("user", "admin"):
        role = "user"

    conn = _get_conn()
    existing = conn.execute("SELECT id FROM users WHERE username = ?", (username,)).fetchone()
    if existing:
        conn.close()
        return False, "用户名已存在"

    _create_user(conn, username, password, role)
    conn.commit()
    conn.close()
    return True, "注册成功"


def login_user(username: str, password: str) -> tuple:
    """登录验证。返回 (success, message, role_or_none)"""
    conn = _get_conn()
    user = conn.execute(
        "SELECT * FROM users WHERE username = ?", (username,)
    ).fetchone()
    conn.close()

    if not user:
        return False, "用户名不存在", None
    if not _verify_password(password, user["password_hash"]):
        return False, "密码错误", None

    # 写入 session
    session["user_id"] = user["id"]
    session["username"] = user["username"]
    session["role"] = user["role"]
    return True, "登录成功", user["role"]


def logout_user():
    session.clear()


def get_current_user() -> dict:
    """返回当前登录用户信息"""
    uid = session.get("user_id")
    if not uid:
        return None
    conn = _get_conn()
    user = conn.execute("SELECT id, username, role, created_at FROM users WHERE id = ?", (uid,)).fetchone()
    conn.close()
    return dict(user) if user else None


def is_logged_in() -> bool:
    return session.get("user_id") is not None


def is_admin() -> bool:
    return session.get("role") == "admin"


# ====== 装饰器 ======

def login_required(f):
    """要求登录"""
    @wraps(f)
    def decorated(*args, **kwargs):
        if not is_logged_in():
            return redirect(url_for("login_page"))
        return f(*args, **kwargs)
    return decorated


def admin_required(f):
    """要求管理员"""
    @wraps(f)
    def decorated(*args, **kwargs):
        if not is_logged_in():
            return redirect(url_for("login_page"))
        if not is_admin():
            return redirect(url_for("user_detection"))
        return f(*args, **kwargs)
    return decorated


# ====== 用户管理（管理员功能） ======

def list_users() -> list:
    """管理员：列出所有用户"""
    conn = _get_conn()
    users = conn.execute(
        "SELECT id, username, role, created_at FROM users ORDER BY id"
    ).fetchall()
    conn.close()
    return [dict(u) for u in users]


def get_user_by_id(uid: int) -> dict:
    """管理员：查看用户详情"""
    conn = _get_conn()
    u = conn.execute(
        "SELECT id, username, role, created_at FROM users WHERE id = ?", (uid,)
    ).fetchone()
    conn.close()
    return dict(u) if u else None


def get_user_stats(uid: int) -> dict:
    """获取用户的实验统计"""
    import sqlite3
    try:
        conn = sqlite3.connect(str(Path("data/experiments.db")))
        conn.row_factory = sqlite3.Row
        row = conn.execute(
            "SELECT COUNT(*) as total, SUM(total_flows) as flows FROM experiments WHERE operator_name = (SELECT username FROM users WHERE id = ?)",
            (uid,),
        ).fetchone()
        conn.close()
        return {"total_experiments": row["total"] or 0, "total_flows": row["flows"] or 0}
    except Exception:
        return {"total_experiments": 0, "total_flows": 0}


def reset_password(uid: int, new_password: str) -> tuple:
    """管理员：重置用户密码"""
    if len(new_password) < 6:
        return False, "密码至少6个字符"
    conn = _get_conn()
    user = conn.execute("SELECT id FROM users WHERE id = ?", (uid,)).fetchone()
    if not user:
        conn.close()
        return False, "用户不存在"
    conn.execute(
        "UPDATE users SET password_hash = ? WHERE id = ?",
        (_hash_password(new_password), uid),
    )
    conn.commit()
    conn.close()
    return True, "密码已重置"


def delete_user(uid: int) -> tuple:
    """管理员：删除用户（不能删除自己，不能删除最后一个管理员）"""
    conn = _get_conn()
    user = conn.execute("SELECT id, username, role FROM users WHERE id = ?", (uid,)).fetchone()
    if not user:
        conn.close()
        return False, "用户不存在"
    # 不能删自己
    current_uid = session.get("user_id")
    if uid == current_uid:
        conn.close()
        return False, "不能删除自己"
    # 不能删除最后一个管理员
    if user["role"] == "admin":
        admin_count = conn.execute(
            "SELECT COUNT(*) FROM users WHERE role = 'admin'"
        ).fetchone()[0]
        if admin_count <= 1:
            conn.close()
            return False, "不能删除唯一的管理员"
    conn.execute("DELETE FROM users WHERE id = ?", (uid,))
    conn.commit()
    conn.close()
    return True, f"用户 '{user['username']}' 已删除"


# 启动时初始化
init_auth_db()
