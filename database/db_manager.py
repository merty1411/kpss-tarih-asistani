"""
SQLite Veritabanı Yönetim Modülü.
Kullanıcı soru çözüm geçmişi, yanlış yapılan sorular ve sohbet oturumlarını saklar.
"""

import json
import sqlite3
from datetime import datetime
from pathlib import Path
from typing import Dict, List, Optional

import config


class DatabaseManager:
    """KPSS Eğitim Asistanı için SQLite veri kalıcılığı katmanı."""

    def __init__(self, db_path: Optional[Path] = None):
        self.db_path = Path(db_path or config.DATABASE_PATH)
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self.init_db()

    def _connect(self) -> sqlite3.Connection:
        conn = sqlite3.connect(self.db_path, check_same_thread=False, timeout=15.0)
        conn.row_factory = sqlite3.Row
        conn.execute("PRAGMA foreign_keys = ON")
        return conn

    def init_db(self) -> None:
        """Gerekli tabloları oluşturur."""
        with self._connect() as conn:
            conn.executescript(
                """
                CREATE TABLE IF NOT EXISTS quiz_attempts (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    session_id TEXT NOT NULL,
                    question_id INTEGER NOT NULL,
                    topic_id TEXT NOT NULL,
                    topic_name TEXT NOT NULL,
                    selected_answer TEXT NOT NULL,
                    correct_answer TEXT NOT NULL,
                    is_correct INTEGER NOT NULL,
                    created_at TEXT NOT NULL
                );

                CREATE TABLE IF NOT EXISTS wrong_questions (
                    question_id INTEGER PRIMARY KEY,
                    topic_id TEXT NOT NULL,
                    wrong_count INTEGER NOT NULL DEFAULT 1,
                    resolved INTEGER NOT NULL DEFAULT 0,
                    last_wrong_at TEXT NOT NULL
                );

                CREATE TABLE IF NOT EXISTS chat_sessions (
                    session_id TEXT PRIMARY KEY,
                    title TEXT NOT NULL,
                    last_topic_id TEXT,
                    last_subtopic_title TEXT,
                    active_question_id INTEGER,
                    last_question_id INTEGER,
                    discussion_context_json TEXT,
                    created_at TEXT NOT NULL,
                    updated_at TEXT NOT NULL
                );

                CREATE TABLE IF NOT EXISTS chat_messages (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    session_id TEXT NOT NULL,
                    role TEXT NOT NULL,
                    content TEXT NOT NULL,
                    intent TEXT,
                    confidence REAL,
                    metadata_json TEXT,
                    created_at TEXT NOT NULL,
                    FOREIGN KEY (session_id) REFERENCES chat_sessions(session_id) ON DELETE CASCADE
                );

                CREATE TABLE IF NOT EXISTS favorites (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    item_type TEXT NOT NULL,
                    ref_key TEXT NOT NULL UNIQUE,
                    title TEXT NOT NULL,
                    content TEXT NOT NULL,
                    topic_name TEXT,
                    created_at TEXT NOT NULL
                );

                CREATE TABLE IF NOT EXISTS user_settings (
                    key TEXT PRIMARY KEY,
                    value TEXT NOT NULL
                );
                """
            )
            # Mevcut veritabanı dosyaları için geriye dönük sütun kontrolü
            cols = {r["name"] for r in conn.execute("PRAGMA table_info(chat_sessions)").fetchall()}
            if "discussion_context_json" not in cols:
                conn.execute("ALTER TABLE chat_sessions ADD COLUMN discussion_context_json TEXT")

    @staticmethod
    def _now_iso() -> str:
        return datetime.now().strftime("%Y-%m-%d %H:%M:%S")

    @staticmethod
    def _today_str() -> str:
        return datetime.now().strftime("%Y-%m-%d")

    def record_quiz_attempt(
        self,
        session_id: str,
        question_id: int,
        topic_id: str,
        topic_name: str,
        selected_answer: str,
        correct_answer: str,
        is_correct: bool,
    ) -> None:
        """Çözülen soruyu kaydeder ve yanlış soru havuzunu günceller."""
        now = self._now_iso()
        with self._connect() as conn:
            conn.execute(
                """
                INSERT INTO quiz_attempts (
                    session_id, question_id, topic_id, topic_name,
                    selected_answer, correct_answer, is_correct, created_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    session_id,
                    question_id,
                    topic_id,
                    topic_name,
                    selected_answer,
                    correct_answer,
                    1 if is_correct else 0,
                    now,
                ),
            )

            if not is_correct:
                conn.execute(
                    """
                    INSERT INTO wrong_questions (question_id, topic_id, wrong_count, resolved, last_wrong_at)
                    VALUES (?, ?, 1, 0, ?)
                    ON CONFLICT(question_id) DO UPDATE SET
                        wrong_count = wrong_count + 1,
                        resolved = 0,
                        last_wrong_at = excluded.last_wrong_at
                    """,
                    (question_id, topic_id, now),
                )
            else:
                conn.execute(
                    """
                    UPDATE wrong_questions
                    SET resolved = 1
                    WHERE question_id = ?
                    """,
                    (question_id,),
                )

    def get_unresolved_wrong_question_ids(self) -> List[int]:
        """Henüz doğru tekrar çözülmemiş yanlış soruların ID listesini döndürür."""
        with self._connect() as conn:
            rows = conn.execute(
                "SELECT question_id FROM wrong_questions WHERE resolved = 0 ORDER BY last_wrong_at DESC"
            ).fetchall()
        return [int(r["question_id"]) for r in rows]

    def get_statistics(self, all_topics: List[Dict]) -> Dict:
        """Kullanıcının genel, günlük, konu bazlı ve zaman serisi istatistiklerini hesaplar."""
        today = self._today_str()
        with self._connect() as conn:
            summary_row = conn.execute(
                """
                SELECT
                    COUNT(*) AS total_answered,
                    COALESCE(SUM(is_correct), 0) AS correct_count
                FROM quiz_attempts
                """
            ).fetchone()

            today_row = conn.execute(
                """
                SELECT
                    COUNT(*) AS today_answered,
                    COALESCE(SUM(is_correct), 0) AS today_correct
                FROM quiz_attempts
                WHERE substr(created_at, 1, 10) = ?
                """,
                (today,),
            ).fetchone()

            topic_rows = conn.execute(
                """
                SELECT
                    topic_id,
                    COUNT(*) AS total,
                    COALESCE(SUM(is_correct), 0) AS correct
                FROM quiz_attempts
                GROUP BY topic_id
                """
            ).fetchall()

            daily_rows = conn.execute(
                """
                SELECT
                    substr(created_at, 1, 10) AS day,
                    COUNT(*) AS total,
                    COALESCE(SUM(is_correct), 0) AS correct
                FROM quiz_attempts
                GROUP BY substr(created_at, 1, 10)
                ORDER BY day ASC
                LIMIT 14
                """
            ).fetchall()

            wrong_count_row = conn.execute(
                "SELECT COUNT(*) AS cnt FROM wrong_questions WHERE resolved = 0"
            ).fetchone()

            recent_rows = conn.execute(
                """
                SELECT question_id, topic_name, selected_answer, correct_answer, is_correct, created_at
                FROM quiz_attempts
                ORDER BY id DESC
                LIMIT 15
                """
            ).fetchall()

        total_answered = int(summary_row["total_answered"])
        correct_count = int(summary_row["correct_count"])
        wrong_count = total_answered - correct_count
        accuracy = round((correct_count / total_answered) * 100, 1) if total_answered else 0.0

        today_answered = int(today_row["today_answered"])
        today_correct = int(today_row["today_correct"])
        today_accuracy = round((today_correct / today_answered) * 100, 1) if today_answered else 0.0

        topic_map = {
            r["topic_id"]: {"total": int(r["total"]), "correct": int(r["correct"])}
            for r in topic_rows
        }

        topic_breakdown = []
        for topic in all_topics:
            tid = topic["id"]
            stats = topic_map.get(tid, {"total": 0, "correct": 0})
            t_total = stats["total"]
            t_correct = stats["correct"]
            t_wrong = t_total - t_correct
            t_acc = round((t_correct / t_total) * 100, 1) if t_total else 0.0
            topic_breakdown.append({
                "topic_id": tid,
                "topic_name": topic["title"],
                "total": t_total,
                "correct": t_correct,
                "wrong": t_wrong,
                "accuracy": t_acc,
            })

        daily_progress = []
        for r in daily_rows:
            d_total = int(r["total"])
            d_correct = int(r["correct"])
            daily_progress.append({
                "date": r["day"],
                "total": d_total,
                "correct": d_correct,
                "accuracy": round((d_correct / d_total) * 100, 1) if d_total else 0.0,
            })

        recent_attempts = [
            {
                "question_id": int(r["question_id"]),
                "topic_name": r["topic_name"],
                "selected_answer": r["selected_answer"],
                "correct_answer": r["correct_answer"],
                "is_correct": bool(r["is_correct"]),
                "created_at": r["created_at"],
            }
            for r in recent_rows
        ]

        return {
            "total_answered": total_answered,
            "correct_count": correct_count,
            "wrong_count": wrong_count,
            "accuracy_percent": accuracy,
            "today_answered": today_answered,
            "today_correct": today_correct,
            "today_accuracy": today_accuracy,
            "unresolved_wrong_count": int(wrong_count_row["cnt"]),
            "topic_breakdown": topic_breakdown,
            "daily_progress": daily_progress,
            "recent_attempts": recent_attempts,
        }

    def reset_quiz_progress(self) -> None:
        """Kullanıcının test geçmişini sıfırlar."""
        with self._connect() as conn:
            conn.execute("DELETE FROM quiz_attempts")
            conn.execute("DELETE FROM wrong_questions")

    def ensure_chat_session(self, session_id: str, title: str = "Yeni KPSS Sohbeti") -> Dict:
        """Oturum yoksa oluşturur, varsa mevcut oturumu döndürür."""
        with self._connect() as conn:
            row = conn.execute(
                "SELECT * FROM chat_sessions WHERE session_id = ?",
                (session_id,),
            ).fetchone()
            if row:
                item = dict(row)
                raw_dc = item.get("discussion_context_json")
                item["discussion_context"] = json.loads(raw_dc) if raw_dc else None
                return item

            now = self._now_iso()
            conn.execute(
                """
                INSERT OR IGNORE INTO chat_sessions (
                    session_id, title, last_topic_id, last_subtopic_title,
                    active_question_id, last_question_id, discussion_context_json, created_at, updated_at
                ) VALUES (?, ?, NULL, NULL, NULL, NULL, NULL, ?, ?)
                """,
                (session_id, title, now, now),
            )
            row = conn.execute(
                "SELECT * FROM chat_sessions WHERE session_id = ?",
                (session_id,),
            ).fetchone()
            item = dict(row)
            raw_dc = item.get("discussion_context_json")
            item["discussion_context"] = json.loads(raw_dc) if raw_dc else None
            return item

    def list_chat_sessions(self) -> List[Dict]:
        """Sohbet oturumlarını mesaj sayısı ve son mesaj önizlemesiyle en güncelden eskiye listeler."""
        with self._connect() as conn:
            rows = conn.execute(
                """
                SELECT
                    s.*,
                    (SELECT COUNT(*) FROM chat_messages m WHERE m.session_id = s.session_id) AS message_count,
                    (
                        SELECT m.content
                        FROM chat_messages m
                        WHERE m.session_id = s.session_id
                        ORDER BY m.id DESC
                        LIMIT 1
                    ) AS last_message
                FROM chat_sessions s
                ORDER BY s.updated_at DESC
                """
            ).fetchall()
        return [dict(r) for r in rows]

    def update_session_context(
        self,
        session_id: str,
        title: Optional[str] = None,
        last_topic_id: Optional[str] = None,
        last_subtopic_title: Optional[str] = None,
        active_question_id: Optional[int] = ...,
        last_question_id: Optional[int] = None,
        discussion_context: Optional[Dict] = ...,
    ) -> None:
        """Sohbet oturumunun aktif konu, soru ve tartışma bağlamını günceller."""
        current = self.ensure_chat_session(session_id)
        new_title = title if title is not None else current["title"]
        new_topic = last_topic_id if last_topic_id is not None else current["last_topic_id"]
        new_subtopic = (
            last_subtopic_title if last_subtopic_title is not None else current["last_subtopic_title"]
        )
        new_active_q = (
            current["active_question_id"] if active_question_id is ... else active_question_id
        )
        new_last_q = last_question_id if last_question_id is not None else current["last_question_id"]
        new_dc_json = (
            current.get("discussion_context_json")
            if discussion_context is ...
            else (json.dumps(discussion_context, ensure_ascii=False) if discussion_context else None)
        )

        with self._connect() as conn:
            conn.execute(
                """
                UPDATE chat_sessions
                SET title = ?,
                    last_topic_id = ?,
                    last_subtopic_title = ?,
                    active_question_id = ?,
                    last_question_id = ?,
                    discussion_context_json = ?,
                    updated_at = ?
                WHERE session_id = ?
                """,
                (
                    new_title,
                    new_topic,
                    new_subtopic,
                    new_active_q,
                    new_last_q,
                    new_dc_json,
                    self._now_iso(),
                    session_id,
                ),
            )

    def save_chat_message(
        self,
        session_id: str,
        role: str,
        content: str,
        intent: Optional[str] = None,
        confidence: Optional[float] = None,
        metadata: Optional[Dict] = None,
    ) -> int:
        """Mesajı veritabanına kaydeder ve eklenen satır ID'sini döndürür."""
        self.ensure_chat_session(session_id)
        now = self._now_iso()
        meta_str = json.dumps(metadata, ensure_ascii=False) if metadata else None
        with self._connect() as conn:
            cur = conn.execute(
                """
                INSERT INTO chat_messages (
                    session_id, role, content, intent, confidence, metadata_json, created_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?)
                """,
                (session_id, role, content, intent, confidence, meta_str, now),
            )
            conn.execute(
                "UPDATE chat_sessions SET updated_at = ? WHERE session_id = ?",
                (now, session_id),
            )
            return int(cur.lastrowid)

    def get_chat_messages(self, session_id: str) -> List[Dict]:
        """Belirli bir oturumdaki tüm sohbet mesajlarını kronolojik sırayla döndürür."""
        with self._connect() as conn:
            rows = conn.execute(
                """
                SELECT id, session_id, role, content, intent, confidence, metadata_json, created_at
                FROM chat_messages
                WHERE session_id = ?
                ORDER BY id ASC
                """,
                (session_id,),
            ).fetchall()

        messages = []
        for r in rows:
            item = dict(r)
            if item["metadata_json"]:
                item["metadata"] = json.loads(item["metadata_json"])
            else:
                item["metadata"] = None
            del item["metadata_json"]
            messages.append(item)
        return messages

    def delete_chat_session(self, session_id: str) -> None:
        """Sohbet oturumunu ve mesajlarını siler."""
        with self._connect() as conn:
            conn.execute("DELETE FROM chat_sessions WHERE session_id = ?", (session_id,))

    def add_favorite(
        self,
        item_type: str,
        ref_key: str,
        title: str,
        content: str,
        topic_name: str = "KPSS Tarih",
    ) -> None:
        """Bir soruyu veya sohbet yanıtını favorilere ekler."""
        now = self._now_iso()
        with self._connect() as conn:
            conn.execute(
                """
                INSERT INTO favorites (item_type, ref_key, title, content, topic_name, created_at)
                VALUES (?, ?, ?, ?, ?, ?)
                ON CONFLICT(ref_key) DO UPDATE SET
                    title = excluded.title,
                    content = excluded.content,
                    topic_name = excluded.topic_name
                """,
                (item_type, ref_key, title, content, topic_name, now),
            )

    def remove_favorite(self, ref_key: str) -> None:
        """Favori kaydını kaldırır."""
        with self._connect() as conn:
            conn.execute("DELETE FROM favorites WHERE ref_key = ?", (ref_key,))

    def is_favorite(self, ref_key: str) -> bool:
        """Kayıt favorilerde mi kontrol eder."""
        with self._connect() as conn:
            row = conn.execute("SELECT 1 FROM favorites WHERE ref_key = ?", (ref_key,)).fetchone()
        return row is not None

    def list_favorites(self, item_type: Optional[str] = None) -> List[Dict]:
        """Favori soruları ve kaydedilmiş notları listeler."""
        with self._connect() as conn:
            if item_type:
                rows = conn.execute(
                    "SELECT * FROM favorites WHERE item_type = ? ORDER BY id DESC",
                    (item_type,),
                ).fetchall()
            else:
                rows = conn.execute("SELECT * FROM favorites ORDER BY id DESC").fetchall()
        return [dict(r) for r in rows]

    def get_setting(self, key: str, default: str = "") -> str:
        """Kullanıcı ayarını döndürür."""
        with self._connect() as conn:
            row = conn.execute("SELECT value FROM user_settings WHERE key = ?", (key,)).fetchone()
        return str(row["value"]) if row else default

    def set_setting(self, key: str, value: str) -> None:
        """Kullanıcı ayarını kaydeder."""
        with self._connect() as conn:
            conn.execute(
                """
                INSERT INTO user_settings (key, value) VALUES (?, ?)
                ON CONFLICT(key) DO UPDATE SET value = excluded.value
                """,
                (key, str(value)),
            )

    def clear_all_user_data(self) -> None:
        """Tüm test geçmişini, sohbetleri ve favorileri temizler."""
        with self._connect() as conn:
            conn.execute("DELETE FROM chat_messages")
            conn.execute("DELETE FROM chat_sessions")
            conn.execute("DELETE FROM wrong_questions")
            conn.execute("DELETE FROM quiz_attempts")
            conn.execute("DELETE FROM favorites")
