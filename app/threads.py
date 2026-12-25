"""Persistent procedural Thought Threads with MAP-Elites Quality-Diversity Archive & IDEAgent Anti-Echo Gate.

Synthesizes:
- State of World Models 2026 (§6.6): procedural thought stages (open -> researched -> hypothesized -> critiqued -> resolved)
- Heuresis (2026) & MAP-Elites (2023): 2D archive grid (Topic Niche x Abstraction Level) + stepping-stone hints
- IDEAgent (2026): lineage comparison against completed & rejected questions + Yield metric
"""

from __future__ import annotations

import json
import math
import re
import sqlite3
import time
from pathlib import Path
from typing import Any, Optional, Sequence

STAGES = ["open", "researched", "hypothesized", "critiqued"]
PROCEDURAL_FEATURES = 8

NICHES = ["self_identity", "mind_cognition", "tech_systems", "human_world"]
ABSTRACTIONS = ["conceptual", "concrete_empirical"]

_UPDATABLE = {"stage", "status", "hypothesis", "critique", "conclusion", "resolved_at", "niche", "abstraction"}


def _tokens(text: str) -> set[str]:
    return set(re.findall(r"[a-z]{3,}", text.lower()))


def _cosine_or_jaccard(
    text_a: str,
    text_b: str,
    emb_a: Optional[Sequence[float]] = None,
    emb_b: Optional[Sequence[float]] = None,
) -> float:
    if emb_a and emb_b and len(emb_a) == len(emb_b):
        dot = sum(x * y for x, y in zip(emb_a, emb_b))
        na = math.sqrt(sum(x * x for x in emb_a))
        nb = math.sqrt(sum(y * y for y in emb_b))
        if na > 1e-8 and nb > 1e-8:
            return max(0.0, dot / (na * nb))
    ta, tb = _tokens(text_a), _tokens(text_b)
    if not ta or not tb:
        return 0.0
    return len(ta & tb) / max(1, len(ta | tb))


def classify_behavioral_cell(question: str) -> tuple[str, str]:
    """Classify a question into a MAP-Elites (niche, abstraction) behavioral cell."""
    low = question.lower()
    if any(w in low for w in ("code", "model", "ai", "algorithm", "system", "software", "network", "compute", "token", "gps", "tool")):
        niche = "tech_systems"
    elif any(w in low for w in ("memory", "brain", "curiosity", "habit", "predict", "mind", "attention", "learn", "think", "emotion")):
        niche = "mind_cognition"
    elif any(w in low for w in ("self", "identity", "freedom", "free", "alive", "conscious", "exist", "purpose", "meaning")):
        niche = "self_identity"
    else:
        niche = "human_world"

    concrete_markers = (
        "how many", "how does", "which study", "evidence", "experiment", "measure", "example",
        "in practice", "test", "happens when", "history of", "real-world", "data",
        "city", "work", "daily", "specific", "compare", "physically", "hippocampus",
        "study", "studies", "effect of", "affect", "rate", "percent",
    )
    abstraction = "concrete_empirical" if any(m in low for m in concrete_markers) else "conceptual"
    return niche, abstraction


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
                    resolved_at REAL,
                    niche TEXT NOT NULL DEFAULT 'mind_cognition',
                    abstraction TEXT NOT NULL DEFAULT 'conceptual',
                    embedding_json TEXT NOT NULL DEFAULT ''
                )
                """
            )
            cols = {row[1] for row in conn.execute("PRAGMA table_info(threads)").fetchall()}
            if "niche" not in cols:
                conn.execute("ALTER TABLE threads ADD COLUMN niche TEXT NOT NULL DEFAULT 'mind_cognition'")
            if "abstraction" not in cols:
                conn.execute("ALTER TABLE threads ADD COLUMN abstraction TEXT NOT NULL DEFAULT 'conceptual'")
            if "embedding_json" not in cols:
                conn.execute("ALTER TABLE threads ADD COLUMN embedding_json TEXT NOT NULL DEFAULT ''")

            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS rejected_questions (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    ts REAL NOT NULL,
                    question TEXT NOT NULL,
                    reason TEXT NOT NULL,
                    embedding_json TEXT NOT NULL DEFAULT ''
                )
                """
            )

    _COLS = (
        "id, created_at, updated_at, origin, question, stage, status, notes, "
        "hypothesis, critique, conclusion, resolved_at, niche, abstraction, embedding_json"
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
            "niche": r[12] or "mind_cognition",
            "abstraction": r[13] or "conceptual",
            "embedding": json.loads(r[14]) if r[14] else None,
        }

    def check_diversity(
        self,
        candidate_question: str,
        embedding: Optional[Sequence[float]] = None,
        threshold: float = 0.78,
    ) -> dict[str, Any]:
        """IDEAgent lineage anti-echo gate: reject questions too close to recent/completed/rejected thoughts."""
        cand_emb = [round(float(x), 5) for x in embedding[:64]] if embedding else None
        max_sim = 0.0
        closest_q = ""

        with self._connect() as conn:
            rows = conn.execute(
                "SELECT question, embedding_json FROM threads ORDER BY id DESC LIMIT 24"
            ).fetchall()
            rej = conn.execute(
                "SELECT question, embedding_json FROM rejected_questions ORDER BY id DESC LIMIT 12"
            ).fetchall()

        for q_text, emb_j in [*rows, *rej]:
            other_emb = json.loads(emb_j) if emb_j else None
            sim = _cosine_or_jaccard(candidate_question, q_text, cand_emb, other_emb)
            if sim > max_sim:
                max_sim = sim
                closest_q = q_text

        niche, abstraction = classify_behavioral_cell(candidate_question)
        return {
            "accepted": max_sim < threshold,
            "max_similarity": round(max_sim, 4),
            "closest_question": closest_q[:120],
            "niche": niche,
            "abstraction": abstraction,
        }

    def record_rejected(
        self, question: str, reason: str, embedding: Optional[Sequence[float]] = None
    ) -> None:
        emb_j = json.dumps([round(float(x), 5) for x in embedding[:64]]) if embedding else ""
        with self._connect() as conn:
            conn.execute(
                "INSERT INTO rejected_questions (ts, question, reason, embedding_json) VALUES (?, ?, ?, ?)",
                (time.time(), question.strip()[:280], reason[:160], emb_j),
            )

    def create(
        self,
        question: str,
        origin: str = "self",
        embedding: Optional[Sequence[float]] = None,
    ) -> dict[str, Any]:
        now = time.time()
        niche, abstraction = classify_behavioral_cell(question)
        emb_j = json.dumps([round(float(x), 5) for x in embedding[:64]]) if embedding else ""
        with self._connect() as conn:
            cur = conn.execute(
                "INSERT INTO threads (created_at, updated_at, origin, question, stage, status, niche, abstraction, embedding_json) "
                "VALUES (?, ?, ?, ?, 'open', 'open', ?, ?, ?)",
                (now, now, origin, question.strip(), niche, abstraction, emb_j),
            )
            thread_id = int(cur.lastrowid)
        return self.get(thread_id)  # type: ignore[return-value]

    def get(self, thread_id: int) -> Optional[dict[str, Any]]:
        with self._connect() as conn:
            r = conn.execute(f"SELECT {self._COLS} FROM threads WHERE id = ?", (thread_id,)).fetchone()
        return self._row(r) if r else None

    def active(self) -> Optional[dict[str, Any]]:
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
        return [{k: v for k, v in self._row(r).items() if k != "embedding"} for r in rows]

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

    def next_stepping_stone_hint(self) -> str:
        """MAP-Elites stepping-stone pressure: steer new self-questions toward under-explored cells."""
        with self._connect() as conn:
            rows = conn.execute("SELECT niche, abstraction FROM threads ORDER BY id DESC LIMIT 20").fetchall()
        counts = {(n, a): 0 for n in NICHES for a in ABSTRACTIONS}
        for n, a in rows:
            if (n, a) in counts:
                counts[(n, a)] += 1
        # Prefer concrete_empirical if conceptual dominates
        best_cell = min(
            counts.keys(),
            key=lambda cell: (counts[cell], 0 if cell[1] == "concrete_empirical" else 1),
        )
        return f"target archive cell: niche='{best_cell[0]}', style='{best_cell[1]}' (concrete/testable over abstract echo)"

    def qd_archive_summary(self) -> dict[str, Any]:
        """Heuresis / IDEAgent Quality-Diversity archive stats + Yield metric."""
        with self._connect() as conn:
            all_rows = conn.execute(f"SELECT {self._COLS} FROM threads ORDER BY id DESC LIMIT 40").fetchall()
            rejected_count = conn.execute("SELECT COUNT(*) FROM rejected_questions").fetchone()[0]

        items = [self._row(r) for r in all_rows]
        grid: dict[str, int] = {f"{n}:{a}": 0 for n in NICHES for a in ABSTRACTIONS}
        for it in items:
            key = f"{it['niche']}:{it['abstraction']}"
            if key in grid:
                grid[key] += 1

        # IDEAgent Yield: greedy maximal mutually diverse set of resolved conclusions (pairwise sim < 0.72)
        resolved = [it for it in items if it["status"] == "resolved" and it["conclusion"]]
        diverse_set: list[dict[str, Any]] = []
        for cand in resolved:
            if all(
                _cosine_or_jaccard(cand["question"], prev["question"], cand["embedding"], prev["embedding"]) < 0.72
                for prev in diverse_set
            ):
                diverse_set.append(cand)

        occupied = sum(1 for v in grid.values() if v > 0)
        return {
            "yield": len(diverse_set),
            "resolved_total": len(resolved),
            "cells_occupied": occupied,
            "cells_total": len(grid),
            "coverage": round(occupied / max(1, len(grid)), 3),
            "rejected_echoes": int(rejected_count),
            "grid": grid,
        }

    def features(self) -> list[float]:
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
