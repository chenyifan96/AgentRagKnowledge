# -*- coding: utf-8 -*-
"""会话历史存储（SQLite）— 多轮对话历史的服务端持久化

设计要点：
- 历史只含服务端自己记录的轮次（web_app 在流水线返回后 append），
  客户端无法伪造 assistant 消息给意图识别注入上下文。
- 会话由 httpOnly cookie 里的 uuid4 会话号标识，本类只认会话号。
- FastAPI 同步端点跑在线程池里，这里每次操作开短连接（sqlite3.connect
  很轻量，短连接天然线程安全），init 时开 WAL 提高并发读写。
- 防无界增长：每会话只保留最近 HISTORY_STORE_PER_SESSION 条；
  超 HISTORY_TTL_HOURS 的会话在启动时整体清理。

表结构:
    messages(id, session_id, role, content, created_at)
"""
import os
import sqlite3
import uuid

from config import (
    HISTORY_DB_PATH,
    HISTORY_TTL_HOURS,
    HISTORY_STORE_PER_SESSION,
)


class HistoryStore:
    def __init__(self, db_path: str = HISTORY_DB_PATH):
        self.db_path = db_path
        os.makedirs(os.path.dirname(db_path) or ".", exist_ok=True)
        with self._conn() as conn:
            conn.execute("PRAGMA journal_mode=WAL")  # 读写不互斥，客服问答读多写少
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS messages (
                    id         INTEGER PRIMARY KEY AUTOINCREMENT,
                    session_id TEXT NOT NULL,
                    role       TEXT NOT NULL CHECK (role IN ('user', 'assistant')),
                    content    TEXT NOT NULL,
                    created_at TEXT NOT NULL DEFAULT (datetime('now', 'localtime'))
                )
                """
            )
            conn.execute(
                "CREATE INDEX IF NOT EXISTS idx_messages_session ON messages (session_id, id)"
            )

    def _conn(self) -> sqlite3.Connection:
        # 每操作短连接：线程池端点并发调用时无需共享连接对象
        conn = sqlite3.connect(self.db_path)
        conn.row_factory = sqlite3.Row
        return conn

    @staticmethod
    def new_session_id() -> str:
        """uuid4 不可枚举，cookie 即会话凭证（无登录体系的单用户场景够用）"""
        return uuid.uuid4().hex

    def get_history(self, session_id: str, limit: int) -> list:
        """最近 limit 条历史，时间正序返回（[(role, content), ...]，喂 rag_pipeline 的格式）"""
        with self._conn() as conn:
            rows = conn.execute(
                "SELECT role, content FROM messages WHERE session_id = ? "
                "ORDER BY id DESC LIMIT ?",
                (session_id, limit),
            ).fetchall()
        return [(r["role"], r["content"]) for r in reversed(rows)]

    def append(self, session_id: str, role: str, content: str) -> None:
        """追加一条消息，并裁掉该会话超出保留上限的旧消息"""
        with self._conn() as conn:
            conn.execute(
                "INSERT INTO messages (session_id, role, content) VALUES (?, ?, ?)",
                (session_id, role, content),
            )
            conn.execute(
                "DELETE FROM messages WHERE session_id = ? AND id NOT IN ("
                "  SELECT id FROM messages WHERE session_id = ? "
                "  ORDER BY id DESC LIMIT ?)",
                (session_id, session_id, HISTORY_STORE_PER_SESSION),
            )

    def get_all(self, session_id: str) -> list:
        """全量历史（刷新恢复用），[{role, content, created_at}, ...] 时间正序"""
        with self._conn() as conn:
            rows = conn.execute(
                "SELECT role, content, created_at FROM messages "
                "WHERE session_id = ? ORDER BY id",
                (session_id,),
            ).fetchall()
        return [dict(r) for r in rows]

    def clear(self, session_id: str) -> None:
        """删除该会话全部消息（「新对话」：换会话号 + 清数据）"""
        with self._conn() as conn:
            conn.execute("DELETE FROM messages WHERE session_id = ?", (session_id,))

    def cleanup_expired(self) -> int:
        """删除超 TTL 的会话数据，返回删除条数（服务启动时调用一次）"""
        with self._conn() as conn:
            cur = conn.execute(
                "DELETE FROM messages WHERE created_at < "
                f"datetime('now', 'localtime', '-{int(HISTORY_TTL_HOURS)} hours')"
            )
            return cur.rowcount
