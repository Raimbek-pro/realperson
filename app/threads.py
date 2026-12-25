"""Persistent procedural Thought Threads (agentic / procedural world state, report §6.6).

Each thread is one of Nora's own open questions moving through explicit stages:

    open -> researched -> hypothesized -> critiqued -> resolved (belief written to memory)

The current thread state is encoded into the World Model's observation vector, so her
neural world model learns which actions actually advance her own train of thought.
"""

from __future__ import annotations

import json
import sqlite3
import time
from pathlib import Path
from typing import Any, Optional

STAGES = ["open", "researched", "hypothesized", "critiqued"]
PROCEDURAL_FEATURES = 8

_UPDATABLE = {"stage", "status", "hypothesis", "critique", "conclusion", "resolved_at"}


class ThreadStore:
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
                CREATE TABLE IF NOT EXISTS threads (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    created_at REAL NOT NULL,
                    updated_at REAL NOT NULL,
                    origin TEXT NOT NULL,
                    question TEXT NOT NULL,
                    stage TEXT NOT NULL,
                    status TEXT NOT NULL,
                    notes TEXT NOT NULL DEFAULT '[]',
                    hypothesis TEXT NOT NULL DEFAULT '',
                    critique TEXT NOT NULL DEFAULT '',
                    conclusion TEXT NOT NULL DEFAULT '',
                    resolved_at REAL
                )
                """
            )

    _COLS = (
        "id, created_at, updated_at, origin, question, stage, status, notes, "
        "hypothesis, critique, conclusion, resolved_at"
    )

    @staticmethod
    def _row(r: tuple) -> dict[str, Any]:
        return {
            "id": r[0],
            "created_at": r[1],
            "updated_at": r[2],
            "origin": r[3],
            "question": r[4],
            "stage": r[5],
            "status": r[6],
            "notes": json.loads(r[7] or "[]"),
            "hypothesis": r[8],
            "critique": r[9],
            "conclusion": r[10],
            "resolved_at": r[11],
        }

    def create(self, question: str, origin: str = "self") -> dict[str, Any]:
        now = time.time()
        with self._connect() as conn:
            cur = conn.execute(
                "INSERT INTO threads (created_at, updated_at, origin, question, stage, status) "
                "VALUES (?, ?, ?, ?, 'open', 'open')",
                (now, now, origin, question.strip()),
            )
            thread_id = int(cur.lastrowid)
        return self.get(thread_id)  # type: ignore[return-value]

    def get(self, thread_id: int) -> Optional[dict[str, Any]]:
        with self._connect() as conn:
            r = conn.execute(f"SELECT {self._COLS} FROM threads WHERE id = ?", (thread_id,)).fetchone()
        return self._row(r) if r else None

    def active(self) -> Optional[dict[str, Any]]:
        """The thread she is currently focused on = most recently touched open thread."""
        with self._connect() as conn:
            r = conn.execute(
                f"SELECT {self._COLS} FROM threads WHERE status = 'open' ORDER BY updated_at DESC, id DESC LIMIT 1"
            ).fetchone()
        return self._row(r) if r else None

    def open_threads(self) -> list[dict[str, Any]]:
        with self._connect() as conn:
            rows = conn.execute(
                f"SELECT {self._COLS} FROM threads WHERE status = 'open' ORDER BY updated_at DESC, id DESC"
            ).fetchall()
        return [self._row(r) for r in rows]

    def recent(self, limit: int = 8) -> list[dict[str, Any]]:
        with self._connect() as conn:
            rows = conn.execute(
                f"SELECT {self._COLS} FROM threads ORDER BY updated_at DESC, id DESC LIMIT ?", (limit,)
            ).fetchall()
        return [self._row(r) for r in rows]

    def update(self, thread_id: int, **fields: Any) -> None:
        clean = {k: v for k, v in fields.items() if k in _UPDATABLE}
        if not clean:
            return
        sets = ", ".join(f"{k} = ?" for k in clean)
        with self._connect() as conn:
            conn.execute(
                f"UPDATE threads SET {sets}, updated_at = ? WHERE id = ?",
                (*clean.values(), time.time(), thread_id),
            )

    def add_note(self, thread_id: int, note: str, keep_last: int = 8) -> None:
        thread = self.get(thread_id)
        if not thread:
            return
        notes = thread["notes"]
        notes.append({"ts": time.time(), "text": note.strip()[:500]})
        notes = notes[-keep_last:]
        with self._connect() as conn:
            conn.execute(
                "UPDATE threads SET notes = ?, updated_at = ? WHERE id = ?",
                (json.dumps(notes, ensure_ascii=False), time.time(), thread_id),
            )

    def resolved_since(self, ts: float) -> int:
        with self._connect() as conn:
            return int(
                conn.execute(
                    "SELECT COUNT(*) FROM threads WHERE status = 'resolved' AND resolved_at >= ?", (ts,)
                ).fetchone()[0]
            )

    def abandon_stale(self, max_idle_seconds: float = 12 * 3600) -> int:
        cutoff = time.time() - max_idle_seconds
        with self._connect() as conn:
            cur = conn.execute(
                "UPDATE threads SET status = 'abandoned', updated_at = ? WHERE status = 'open' AND updated_at < ?",
                (time.time(), cutoff),
            )
            return cur.rowcount

    def features(self) -> list[float]:
        """8-dim procedural state for the World Model observation vector.

        [has_active, stage_open, stage_researched, stage_hypothesized, stage_critiqued,
         progress, open_thread_count, recently_resolved_count]
        """
        feats = [0.0] * PROCEDURAL_FEATURES
        active = self.active()
        if active:
            idx = STAGES.index(active["stage"]) if active["stage"] in STAGES else 0
            feats[0] = 1.0
            feats[1 + idx] = 1.0
            feats[5] = idx / 4.0
        feats[6] = min(1.0, len(self.open_threads()) / 3.0)
        feats[7] = min(1.0, self.resolved_since(time.time() - 2 * 3600) / 3.0)
        return feats
