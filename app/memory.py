from __future__ import annotations

import json
import random
import re
import sqlite3
import time
from abc import ABC, abstractmethod
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, List, Optional


@dataclass
class Fact:
    id: int
    subject: str
    relation: str
    obj: str
    fact_text: str
    salience: float
    valid_at: float
    invalid_at: Optional[float]
    episode_id: Optional[int]

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


class BaseTemporalMemory(ABC):
    @abstractmethod
    async def add_episode(
        self,
        source: str,
        content: str,
        role: str = "user",
        salience: float = 0.5,
        extracted_facts: Optional[list[dict[str, Any]]] = None,
    ) -> int:
        ...

    @abstractmethod
    async def search(self, query: str, limit: int = 6, include_invalidated: bool = False) -> list[Fact]:
        ...

    @abstractmethod
    async def associative_sample(self, k: int = 2) -> list[Fact]:
        ...

    @abstractmethod
    async def snapshot(self) -> dict[str, Any]:
        ...

    async def invalidate_fact(self, fact_id: int) -> bool:
        """Mark a fact as superseded (belief revision). Backends that self-manage contradictions may no-op."""
        return False


# Relations where a new fact supersedes an older active fact on the same (subject, relation)
EXCLUSIVE_RELATIONS = {
    "works_at",
    "lives_in",
    "prefers_drink",
    "current_goal",
    "current_mood",
    "feels_about",
    "stance_on",
}


def heuristic_extract_facts(content: str, role: str = "user") -> list[dict[str, Any]]:
    """Lightweight zero-cost temporal fact extractor for local_sim mode.

    Catches common preference/life/opinion statements so temporal invalidation
    (valid_at / invalid_at) can be verified locally without burning LLM tokens.
    """
    subject = "User" if role == "user" else "Nora"
    facts: list[dict[str, Any]] = []
    text = content.strip()
    lower = text.lower()

    patterns = [
        (r"\bi (?:really )?(?:love|like|enjoy) ([a-z0-9\s\-]{2,40})", "feels_about", "likes"),
        (r"\bi (?:really )?(?:hate|dislike|can't stand) ([a-z0-9\s\-]{2,40})", "feels_about", "dislikes"),
        (r"\bi work at ([a-z0-9\s\-&]{2,40})", "works_at", ""),
        (r"\bi live in ([a-z0-9\s\-,]{2,40})", "lives_in", ""),
        (r"\bmy goal is (?:to )?([^.!?\n]{3,80})", "current_goal", ""),
        (r"\bi believe (?:that )?([^.!?\n]{4,90})", "believes", ""),
        (r"\bmy name is ([a-zA-Z0-9_\-]{2,30})", "named", ""),
    ]

    for pattern, relation, prefix in patterns:
        match = re.search(pattern, lower)
        if not match:
            continue
        raw_obj = match.group(1).strip(" .,!?")
        if not raw_obj:
            continue
        if relation == "feels_about":
            # Key relation by topic so "hates coffee" -> "likes coffee" invalidates cleanly!
            topic = raw_obj.split(" because ")[0].split(" now")[0].strip()
            rel_key = f"feels_about:{topic}"
            fact_text = f"{subject} {prefix} {topic}"
            facts.append(
                {
                    "subject": subject,
                    "relation": rel_key,
                    "obj": prefix,
                    "fact_text": fact_text,
                    "salience": 0.78,
                    "exclusive": True,
                }
            )
        else:
            fact_text = f"{subject} {relation.replace('_', ' ')} {raw_obj}"
            facts.append(
                {
                    "subject": subject,
                    "relation": relation,
                    "obj": raw_obj,
                    "fact_text": fact_text,
                    "salience": 0.75,
                    "exclusive": relation in EXCLUSIVE_RELATIONS,
                }
            )

    return facts


class LocalTemporalGraph(BaseTemporalMemory):
    """SQLite-backed temporal knowledge graph implementing Graphiti's core model:
    Episodes -> Entities -> Temporal Edges (valid_at / invalid_at) with salience.
    Zero Docker, zero cloud cost, ~5 MB RAM.
    """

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
                CREATE TABLE IF NOT EXISTS episodes (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    ts REAL NOT NULL,
                    source TEXT NOT NULL,
                    role TEXT NOT NULL,
                    content TEXT NOT NULL,
                    salience REAL NOT NULL
                )
                """
            )
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS entities (
                    name TEXT PRIMARY KEY,
                    entity_type TEXT NOT NULL,
                    summary TEXT NOT NULL,
                    updated_at REAL NOT NULL
                )
                """
            )
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS edges (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    subject TEXT NOT NULL,
                    relation TEXT NOT NULL,
                    obj TEXT NOT NULL,
                    fact_text TEXT NOT NULL,
                    salience REAL NOT NULL,
                    valid_at REAL NOT NULL,
                    invalid_at REAL,
                    episode_id INTEGER
                )
                """
            )

    def _upsert_entity(self, conn: sqlite3.Connection, name: str, entity_type: str, snippet: str, now: float) -> None:
        row = conn.execute("SELECT summary FROM entities WHERE name = ?", (name,)).fetchone()
        if not row:
            conn.execute(
                "INSERT INTO entities (name, entity_type, summary, updated_at) VALUES (?, ?, ?, ?)",
                (name, entity_type, snippet[:300], now),
            )
        else:
            existing = row[0]
            if snippet not in existing:
                updated = (existing + " | " + snippet)[-400:]
                conn.execute(
                    "UPDATE entities SET summary = ?, updated_at = ? WHERE name = ?",
                    (updated, now, name),
                )

    def upsert_fact(
        self,
        subject: str,
        relation: str,
        obj: str,
        fact_text: str,
        episode_id: Optional[int] = None,
        salience: float = 0.65,
        exclusive: bool = False,
        now: Optional[float] = None,
    ) -> int:
        ts = now or time.time()
        with self._connect() as conn:
            # Skip exact duplicate active fact
            dup = conn.execute(
                "SELECT id FROM edges WHERE subject = ? AND relation = ? AND obj = ? AND invalid_at IS NULL",
                (subject, relation, obj),
            ).fetchone()
            if dup:
                return int(dup[0])

            # Temporal invalidation: supersede conflicting active edge without deleting history
            is_exclusive = exclusive or relation in EXCLUSIVE_RELATIONS or relation.startswith("feels_about:")
            if is_exclusive:
                conn.execute(
                    "UPDATE edges SET invalid_at = ? WHERE subject = ? AND relation = ? AND invalid_at IS NULL",
                    (ts, subject, relation),
                )

            cur = conn.execute(
                """
                INSERT INTO edges (subject, relation, obj, fact_text, salience, valid_at, invalid_at, episode_id)
                VALUES (?, ?, ?, ?, ?, ?, NULL, ?)
                """,
                (subject, relation, obj, fact_text, salience, ts, episode_id),
            )
            self._upsert_entity(conn, subject, "Person", fact_text, ts)
            self._upsert_entity(conn, obj, "Concept", fact_text, ts)
            return int(cur.lastrowid)

    async def add_episode(
        self,
        source: str,
        content: str,
        role: str = "user",
        salience: float = 0.5,
        extracted_facts: Optional[list[dict[str, Any]]] = None,
    ) -> int:
        now = time.time()
        with self._connect() as conn:
            cur = conn.execute(
                "INSERT INTO episodes (ts, source, role, content, salience) VALUES (?, ?, ?, ?, ?)",
                (now, source, role, content, salience),
            )
            episode_id = int(cur.lastrowid)

        facts = extracted_facts if extracted_facts is not None else heuristic_extract_facts(content, role=role)
        for f in facts:
            self.upsert_fact(
                subject=str(f.get("subject", "User")),
                relation=str(f.get("relation", "mentioned")),
                obj=str(f.get("obj", "")),
                fact_text=str(f.get("fact_text", content[:140])),
                episode_id=episode_id,
                salience=float(f.get("salience", salience)),
                exclusive=bool(f.get("exclusive", False)),
                now=now,
            )
        return episode_id

    async def search(self, query: str, limit: int = 6, include_invalidated: bool = False) -> list[Fact]:
        tokens = set(re.findall(r"[a-z0-9]{2,}", query.lower()))
        where = "" if include_invalidated else "WHERE invalid_at IS NULL"
        with self._connect() as conn:
            rows = conn.execute(
                f"SELECT id, subject, relation, obj, fact_text, salience, valid_at, invalid_at, episode_id "
                f"FROM edges {where} ORDER BY id DESC LIMIT 200"
            ).fetchall()

        now = time.time()
        scored: list[tuple[float, Fact]] = []
        for r in rows:
            fact = Fact(*r)
            fact_tokens = set(re.findall(r"[a-z0-9]{2,}", fact.fact_text.lower()))
            overlap = len(tokens & fact_tokens) / max(1, len(tokens)) if tokens else 0.0
            age_hours = max(0.0, (now - fact.valid_at) / 3600.0)
            recency = 1.0 / (1.0 + age_hours / 24.0)
            active_bonus = 0.15 if fact.invalid_at is None else -0.10
            score = 0.55 * overlap + 0.25 * fact.salience + 0.20 * recency + active_bonus
            scored.append((score, fact))

        scored.sort(key=lambda x: x[0], reverse=True)
        return [f for _, f in scored[:limit]]

    async def invalidate_fact(self, fact_id: int) -> bool:
        with self._connect() as conn:
            cur = conn.execute(
                "UPDATE edges SET invalid_at = ? WHERE id = ? AND invalid_at IS NULL", (time.time(), fact_id)
            )
            return cur.rowcount > 0

    async def associative_sample(self, k: int = 2) -> list[Fact]:
        with self._connect() as conn:
            rows = conn.execute(
                "SELECT id, subject, relation, obj, fact_text, salience, valid_at, invalid_at, episode_id "
                "FROM edges WHERE invalid_at IS NULL ORDER BY salience DESC LIMIT 40"
            ).fetchall()
        if not rows:
            return []
        facts = [Fact(*r) for r in rows]
        if len(facts) <= k:
            return facts
        weights = [max(0.1, f.salience) for f in facts]
        chosen: list[Fact] = []
        pool = list(zip(facts, weights))
        for _ in range(min(k, len(pool))):
            pick = random.choices([p[0] for p in pool], weights=[p[1] for p in pool], k=1)[0]
            chosen.append(pick)
            pool = [p for p in pool if p[0].id != pick.id]
        return chosen

    async def recent_episodes(self, limit: int = 12) -> list[dict[str, Any]]:
        with self._connect() as conn:
            rows = conn.execute(
                "SELECT id, ts, source, role, content, salience FROM episodes ORDER BY id DESC LIMIT ?",
                (limit,),
            ).fetchall()
        return [
            {"id": r[0], "ts": r[1], "source": r[2], "role": r[3], "content": r[4], "salience": r[5]}
            for r in rows
        ]

    async def snapshot(self) -> dict[str, Any]:
        with self._connect() as conn:
            ep_count = conn.execute("SELECT COUNT(*) FROM episodes").fetchone()[0]
            ent_count = conn.execute("SELECT COUNT(*) FROM entities").fetchone()[0]
            active_rows = conn.execute(
                "SELECT id, subject, relation, obj, fact_text, salience, valid_at, invalid_at, episode_id "
                "FROM edges WHERE invalid_at IS NULL ORDER BY id DESC LIMIT 20"
            ).fetchall()
            hist_rows = conn.execute(
                "SELECT id, subject, relation, obj, fact_text, salience, valid_at, invalid_at, episode_id "
                "FROM edges WHERE invalid_at IS NOT NULL ORDER BY invalid_at DESC LIMIT 10"
            ).fetchall()
        return {
            "backend": "local_graph",
            "episode_count": ep_count,
            "entity_count": ent_count,
            "active_facts": [Fact(*r).to_dict() for r in active_rows],
            "invalidated_facts": [Fact(*r).to_dict() for r in hist_rows],
        }


class GraphitiMemoryAdapter(BaseTemporalMemory):
    """Adapter for real getzep/graphiti (Neo4j / FalkorDB).

    Activate by installing `graphiti-core` and setting MEMORY_BACKEND=graphiti + NEO4J_* in `.env`.
    """

    def __init__(self, uri: str, user: str, password: str):
        try:
            from graphiti_core import Graphiti  # type: ignore
        except ImportError as exc:
            raise RuntimeError(
                "graphiti-core is not installed. Run `pip install graphiti-core` or use MEMORY_BACKEND=local_graph."
            ) from exc
        self._graphiti = Graphiti(uri, user, password)
        self._initialized = False

    async def _ensure_indices(self) -> None:
        if not self._initialized:
            await self._graphiti.build_indices_and_constraints()
            self._initialized = True

    async def add_episode(
        self,
        source: str,
        content: str,
        role: str = "user",
        salience: float = 0.5,
        extracted_facts: Optional[list[dict[str, Any]]] = None,
    ) -> int:
        await self._ensure_indices()
        from graphiti_core.nodes import EpisodeType  # type: ignore

        await self._graphiti.add_episode(
            name=f"{source}_{int(time.time())}",
            episode_body=f"[{role}] {content}",
            source=EpisodeType.message,
            source_description=source,
            reference_time=datetime.now(timezone.utc),
        )
        return int(time.time())

    async def search(self, query: str, limit: int = 6, include_invalidated: bool = False) -> list[Fact]:
        await self._ensure_indices()
        edges = await self._graphiti.search(query=query, num_results=limit)
        results: list[Fact] = []
        for idx, edge in enumerate(edges):
            invalid = getattr(edge, "invalid_at", None)
            if invalid and not include_invalidated:
                continue
            results.append(
                Fact(
                    id=idx,
                    subject=str(getattr(edge, "source_node_uuid", "entity")),
                    relation=str(getattr(edge, "name", "related_to")),
                    obj=str(getattr(edge, "target_node_uuid", "entity")),
                    fact_text=str(getattr(edge, "fact", "")),
                    salience=0.7,
                    valid_at=time.time(),
                    invalid_at=None if not invalid else time.time(),
                    episode_id=None,
                )
            )
        return results

    async def associative_sample(self, k: int = 2) -> list[Fact]:
        return await self.search("beliefs goals memories feelings", limit=k)

    async def snapshot(self) -> dict[str, Any]:
        recent = await self.search("recent events beliefs goals", limit=12)
        return {
            "backend": "graphiti",
            "episode_count": -1,
            "entity_count": -1,
            "active_facts": [f.to_dict() for f in recent],
            "invalidated_facts": [],
        }
