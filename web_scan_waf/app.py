"""深度学习网络入侵检测系统 — 启动入口"""
from app.app import app, socketio

if __name__ == "__main__":
    socketio.run(app, host="0.0.0.0", port=5000, debug=True)
