"""实验日志数据库 — SQLite 持久化每次检测记录"""
import json
import sqlite3
from datetime import datetime
from pathlib import Path
from typing import Optional


DB_PATH = Path("data/experiments.db")


def get_conn():
    """获取数据库连接"""
    DB_PATH.parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(str(DB_PATH))
    conn.row_factory = sqlite3.Row
    conn.execute("PRAGMA journal_mode=WAL")
    return conn


def init_db():
    """初始化数据库表"""
    conn = get_conn()
    conn.execute("""
        CREATE TABLE IF NOT EXISTS experiments (
            id              INTEGER PRIMARY KEY AUTOINCREMENT,
            experiment_name TEXT NOT NULL,
            operator_name   TEXT DEFAULT '',
            model_name      TEXT NOT NULL,
            model_type      TEXT DEFAULT '',
            model_params    INTEGER DEFAULT 0,
            mode            TEXT NOT NULL DEFAULT 'classification',
            filename        TEXT DEFAULT '',
            total_flows     INTEGER DEFAULT 0,
            class_counts    TEXT DEFAULT '{}',
            avg_confidence  REAL DEFAULT 0.0,
            attack_count    INTEGER DEFAULT 0,
            attack_ratio    REAL DEFAULT 0.0,
            elapsed_seconds REAL DEFAULT 0.0,
            config_json     TEXT DEFAULT '{}',
            result_summary  TEXT DEFAULT '{}',
            notes           TEXT DEFAULT '',
            created_at      TIMESTAMP DEFAULT CURRENT_TIMESTAMP
        )
    """)
    conn.commit()
    conn.close()


def save_experiment(data: dict) -> int:
    """保存实验记录，返回 ID"""
    conn = get_conn()
    # 将复杂字段序列化为 JSON 字符串
    for field in ("class_counts", "config_json", "result_summary"):
        if field in data and isinstance(data[field], (dict, list)):
            data[field] = json.dumps(data[field], ensure_ascii=False)

    columns = [
        "experiment_name", "operator_name", "model_name", "model_type",
        "model_params", "mode", "filename", "total_flows", "class_counts",
        "avg_confidence", "attack_count", "attack_ratio", "elapsed_seconds",
        "config_json", "result_summary", "notes",
    ]
    values = {k: data.get(k, "") for k in columns}
    placeholders = ", ".join([f":{k}" for k in columns])
    cols = ", ".join(columns)

    cursor = conn.execute(
        f"INSERT INTO experiments ({cols}) VALUES ({placeholders})",
        values,
    )
    conn.commit()
    eid = cursor.lastrowid
    conn.close()
    return eid


def get_experiments(limit: int = 50, offset: int = 0,
                    model_name: str = "", operator: str = "",
                    search: str = "") -> list:
    """分页查询实验列表"""
    conn = get_conn()
    where = []
    params = {}
    if model_name:
        where.append("model_name = :model_name")
        params["model_name"] = model_name
    if operator:
        where.append("operator_name LIKE :operator")
        params["operator"] = f"%{operator}%"
    if search:
        where.append("(experiment_name LIKE :search OR notes LIKE :search2)")
        params["search"] = f"%{search}%"
        params["search2"] = f"%{search}%"

    clause = "WHERE " + " AND ".join(where) if where else ""
    rows = conn.execute(
        f"SELECT * FROM experiments {clause} ORDER BY id DESC LIMIT :limit OFFSET :offset",
        {**params, "limit": limit, "offset": offset},
    ).fetchall()

    # 解析 JSON 字段
    results = []
    for row in rows:
        d = dict(row)
        for field in ("class_counts", "config_json", "result_summary"):
            try:
                d[field] = json.loads(d[field]) if d.get(field) else {}
            except (json.JSONDecodeError, TypeError):
                d[field] = d.get(field, {})
        results.append(d)

    # 获取总数
    total = conn.execute(
        f"SELECT COUNT(*) as cnt FROM experiments {clause}", params
    ).fetchone()["cnt"]
    conn.close()
    return results, total


def get_experiment_by_id(eid: int) -> Optional[dict]:
    """获取单条实验详情"""
    conn = get_conn()
    row = conn.execute("SELECT * FROM experiments WHERE id = ?", (eid,)).fetchone()
    conn.close()
    if not row:
        return None
    d = dict(row)
    for field in ("class_counts", "config_json", "result_summary"):
        try:
            d[field] = json.loads(d[field]) if d.get(field) else {}
        except (json.JSONDecodeError, TypeError):
            d[field] = d.get(field, {})
    return d


def delete_experiment(eid: int) -> bool:
    """删除实验记录"""
    conn = get_conn()
    cursor = conn.execute("DELETE FROM experiments WHERE id = ?", (eid,))
    conn.commit()
    deleted = cursor.rowcount > 0
    conn.close()
    return deleted


def get_stats() -> dict:
    """获取实验统计摘要（仪表盘用）"""
    conn = get_conn()
    stats = {}

    # 总计
    row = conn.execute("""
        SELECT COUNT(*) as total_exps, SUM(total_flows) as total_flows,
               AVG(avg_confidence) as avg_conf, AVG(elapsed_seconds) as avg_elapsed
        FROM experiments
    """).fetchone()
    stats["total_experiments"] = row["total_exps"] or 0
    stats["total_flows"] = row["total_flows"] or 0
    stats["avg_confidence"] = round(row["avg_conf"] or 0, 4)
    stats["avg_elapsed"] = round(row["avg_elapsed"] or 0, 2)

    # 按模型统计
    model_rows = conn.execute("""
        SELECT model_name, COUNT(*) as cnt, AVG(avg_confidence) as avg_conf
        FROM experiments GROUP BY model_name ORDER BY cnt DESC
    """).fetchall()
    stats["model_usage"] = [{"model": r["model_name"], "count": r["cnt"],
                             "avg_confidence": round(r["avg_conf"] or 0, 4)}
                            for r in model_rows]

    # 按日期统计
    date_rows = conn.execute("""
        SELECT DATE(created_at) as dt, COUNT(*) as cnt
        FROM experiments GROUP BY dt ORDER BY dt DESC LIMIT 30
    """).fetchall()
    stats["daily_experiments"] = [{"date": r["dt"], "count": r["cnt"]}
                                  for r in reversed(date_rows)]

    # 最近10条
    recent = conn.execute("""
        SELECT id, experiment_name, model_name, total_flows, attack_ratio,
               avg_confidence, created_at
        FROM experiments ORDER BY id DESC LIMIT 10
    """).fetchall()
    stats["recent"] = [dict(r) for r in recent]

    conn.close()
    return stats


# 启动时自动初始化
init_db()
