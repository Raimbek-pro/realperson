from __future__ import annotations

import json
import sqlite3
import time
from pathlib import Path
from typing import Any, Optional


class DatasetStore:
    """Collects live turns, DPO (chosen vs rejected) pairs, and immediately distilled Style Lessons."""

    def __init__(self, db_path: Path):
        self.db_path = db_path
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self._init_db()

    def _connect(self) -> sqlite3.Connection:
        return sqlite3.connect(self.db_path)

    def _init_db(self) -> None:
        with self._connect() as conn:
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS turns (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    ts REAL NOT NULL,
                    source TEXT NOT NULL,
                    system_prompt TEXT NOT NULL,
                    user_message TEXT NOT NULL,
                    assistant_reply TEXT NOT NULL,
                    rating TEXT DEFAULT '',
                    ideal_reply TEXT DEFAULT '',
                    action_idx INTEGER DEFAULT 0,
                    obs_json TEXT DEFAULT ''
                )
                """
            )
            # Safe migration for existing databases
            cols = {row[1] for row in conn.execute("PRAGMA table_info(turns)").fetchall()}
            if "action_idx" not in cols:
                conn.execute("ALTER TABLE turns ADD COLUMN action_idx INTEGER DEFAULT 0")
            if "obs_json" not in cols:
                conn.execute("ALTER TABLE turns ADD COLUMN obs_json TEXT DEFAULT ''")

            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS style_lessons (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    ts REAL NOT NULL,
                    turn_id INTEGER NOT NULL,
                    user_message TEXT NOT NULL,
                    rejected_reply TEXT NOT NULL,
                    chosen_reply TEXT NOT NULL,
                    lesson TEXT NOT NULL,
                    avoid TEXT DEFAULT ''
                )
                """
            )

    def record_turn(
        self,
        source: str,
        system_prompt: str,
        user_message: str,
        assistant_reply: str,
        action_idx: int = 0,
        obs: Optional[list[float]] = None,
    ) -> int:
        obs_json = json.dumps(obs) if obs is not None else ""
        with self._connect() as conn:
            cur = conn.execute(
                """
                INSERT INTO turns (ts, source, system_prompt, user_message, assistant_reply, action_idx, obs_json)
                VALUES (?, ?, ?, ?, ?, ?, ?)
                """,
                (time.time(), source, system_prompt, user_message, assistant_reply, int(action_idx), obs_json),
            )
            return int(cur.lastrowid)

    def get_turn(self, turn_id: int) -> Optional[dict[str, Any]]:
        with self._connect() as conn:
            r = conn.execute(
                """
                SELECT id, ts, source, user_message, assistant_reply, rating, ideal_reply, action_idx, obs_json
                FROM turns WHERE id = ?
                """,
                (turn_id,),
            ).fetchone()
        if not r:
            return None
        return {
            "id": r[0],
            "ts": r[1],
            "source": r[2],
            "user_message": r[3],
            "assistant_reply": r[4],
            "rating": r[5],
            "ideal_reply": r[6],
            "action_idx": int(r[7] or 0),
            "obs": json.loads(r[8]) if r[8] else None,
        }

    def rate_turn(self, turn_id: int, rating: str, ideal_reply: str = "") -> bool:
        with self._connect() as conn:
            cur = conn.execute(
                "UPDATE turns SET rating = ?, ideal_reply = ? WHERE id = ?",
                (rating, ideal_reply.strip(), turn_id),
            )
            return cur.rowcount > 0

    def add_style_lesson(
        self,
        turn_id: int,
        user_message: str,
        rejected_reply: str,
        chosen_reply: str,
        lesson: str,
        avoid: str = "",
    ) -> int:
        with self._connect() as conn:
            cur = conn.execute(
                """
                INSERT INTO style_lessons (ts, turn_id, user_message, rejected_reply, chosen_reply, lesson, avoid)
                VALUES (?, ?, ?, ?, ?, ?, ?)
                """,
                (time.time(), turn_id, user_message, rejected_reply, chosen_reply, lesson.strip(), avoid.strip()),
            )
            return int(cur.lastrowid)

    def active_style_lessons(self, limit: int = 6) -> list[dict[str, Any]]:
        with self._connect() as conn:
            rows = conn.execute(
                """
                SELECT id, ts, turn_id, user_message, rejected_reply, chosen_reply, lesson, avoid
                FROM style_lessons ORDER BY id DESC LIMIT ?
                """,
                (limit,),
            ).fetchall()
        return [
            {
                "id": r[0],
                "ts": r[1],
                "turn_id": r[2],
                "user_message": r[3],
                "rejected_reply": r[4],
                "chosen_reply": r[5],
                "lesson": r[6],
                "avoid": r[7],
            }
            for r in rows
        ]

    def last_message_source(self) -> Optional[dict[str, Any]]:
        with self._connect() as conn:
            r = conn.execute(
                "SELECT id, ts, source, action_idx, obs_json FROM turns ORDER BY id DESC LIMIT 1"
            ).fetchone()
        if not r:
            return None
        return {
            "id": r[0],
            "ts": r[1],
            "source": r[2],
            "action_idx": int(r[3] or 0),
            "obs": json.loads(r[4]) if r[4] else None,
        }

    def recent_messages(self, limit: int = 40) -> list[dict[str, Any]]:
        with self._connect() as conn:
            rows = conn.execute(
                """
                SELECT id, ts, source, user_message, assistant_reply, rating, ideal_reply
                FROM turns ORDER BY id DESC LIMIT ?
                """,
                (limit,),
            ).fetchall()
        rows.reverse()
        return [
            {
                "id": r[0],
                "ts": r[1],
                "source": r[2],
                "user_message": r[3],
                "assistant_reply": r[4],
                "rating": r[5],
                "ideal_reply": r[6],
            }
            for r in rows
        ]

    def stats(self) -> dict[str, int]:
        with self._connect() as conn:
            total = conn.execute("SELECT COUNT(*) FROM turns").fetchone()[0]
            sft = conn.execute(
                "SELECT COUNT(*) FROM turns WHERE rating = 'good' OR ideal_reply != ''"
            ).fetchone()[0]
            dpo = conn.execute(
                "SELECT COUNT(*) FROM turns WHERE rating = 'robotic' AND ideal_reply != ''"
            ).fetchone()[0]
            lessons = conn.execute("SELECT COUNT(*) FROM style_lessons").fetchone()[0]
        return {"total_turns": total, "sft_ready": sft, "dpo_ready": dpo, "style_lessons": lessons}

    def export_jsonl(self, out_dir: Path) -> dict[str, Any]:
        out_dir.mkdir(parents=True, exist_ok=True)
        sft_path = out_dir / "sft.jsonl"
        dpo_path = out_dir / "dpo.jsonl"

        with self._connect() as conn:
            rows = conn.execute(
                "SELECT system_prompt, user_message, assistant_reply, rating, ideal_reply FROM turns ORDER BY id ASC"
            ).fetchall()

        sft_count = 0
        dpo_count = 0
        with sft_path.open("w", encoding="utf-8") as sft_f, dpo_path.open("w", encoding="utf-8") as dpo_f:
            for sys_p, user_m, reply, rating, ideal in rows:
                target_reply: Optional[str] = None
                if ideal:
                    target_reply = ideal
                elif rating == "good":
                    target_reply = reply

                if target_reply:
                    record = {
                        "messages": [
                            {"role": "system", "content": sys_p},
                            {"role": "user", "content": user_m},
                            {"role": "assistant", "content": target_reply},
                        ]
                    }
                    sft_f.write(json.dumps(record, ensure_ascii=False) + "\n")
                    sft_count += 1

                if rating == "robotic" and ideal:
                    dpo_record = {
                        "prompt": f"{sys_p}\n\nUser: {user_m}",
                        "chosen": ideal,
                        "rejected": reply,
                    }
                    dpo_f.write(json.dumps(dpo_record, ensure_ascii=False) + "\n")
                    dpo_count += 1

        return {
            "sft_path": str(sft_path),
            "sft_count": sft_count,
            "dpo_path": str(dpo_path),
            "dpo_count": dpo_count,
        }
