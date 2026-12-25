from __future__ import annotations

import json
import logging
import math
import random
import re
import sqlite3
import time
from abc import ABC, abstractmethod
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, List, Optional, Sequence

from pydantic import BaseModel, Field


@dataclass
class Fact:
    id: Any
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


logger = logging.getLogger(__name__)


# Custom cognitive ontology for real getzep/graphiti entity extraction
# Note: Graphiti protects 'summary', 'name', 'uuid', 'labels', 'created_at', 'group_id'.
class Belief(BaseModel):
    """A belief, worldview stance, or conclusion held by Nora or the user."""
    statement: Optional[str] = Field(default=None, description="Core claim or stance")


class Goal(BaseModel):
    """An active goal, aspiration, or ongoing inquiry."""
    objective: Optional[str] = Field(default=None, description="What is being pursued")


class StylePreference(BaseModel):
    """A conversational style, tone, or behavioral preference learned from feedback."""
    rule: Optional[str] = Field(default=None, description="Preferred or avoided tone/habit")


class OpenQuestion(BaseModel):
    """An unresolved philosophical or practical question being explored."""
    inquiry: Optional[str] = Field(default=None, description="The open question")


GRAPHITI_ENTITY_TYPES = {
    "Belief": Belief,
    "Goal": Goal,
    "StylePreference": StylePreference,
    "OpenQuestion": OpenQuestion,
}


class BaseTemporalMemory(ABC):
    @abstractmethod
    async def add_episode(
        self,
        source: str,
        content: str,
        role: str = "user",
        salience: float = 0.5,
        extracted_facts: Optional[list[dict[str, Any]]] = None,
        embedding: Optional[Sequence[float]] = None,
    ) -> int:
        ...

    @abstractmethod
    async def search(
        self,
        query: str,
        limit: int = 6,
        include_invalidated: bool = False,
        query_embedding: Optional[Sequence[float]] = None,
    ) -> list[Fact]:
        ...

    @abstractmethod
    async def associative_sample(self, k: int = 2) -> list[Fact]:
        ...

    @abstractmethod
    async def snapshot(self) -> dict[str, Any]:
        ...

    async def invalidate_fact(self, fact_id: Any) -> bool:
        """Mark a fact as superseded (belief revision)."""
        return False

    async def close(self) -> None:
        return None


EXCLUSIVE_RELATIONS = {
    "works_at",
    "lives_in",
    "prefers_drink",
    "current_goal",
    "current_mood",
    "feels_about",
    "stance_on",
}


def _cosine_sim(a: Sequence[float], b: Sequence[float]) -> float:
    if not a or not b or len(a) != len(b):
        return 0.0
    dot = sum(x * y for x, y in zip(a, b))
    na = math.sqrt(sum(x * x for x in a))
    nb = math.sqrt(sum(y * y for y in b))
    if na < 1e-8 or nb < 1e-8:
        return 0.0
    return dot / (na * nb)


def heuristic_extract_facts(content: str, role: str = "user") -> list[dict[str, Any]]:
    """Lightweight zero-cost temporal fact extractor for local_sim mode."""
    subject = "User" if role == "user" else "Nora"
    facts: list[dict[str, Any]] = []
    lower = content.strip().lower()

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
    Episodes -> Entities -> Temporal Edges (valid_at / invalid_at) with optional dense embeddings
    and 1-hop entity neighbor expansion.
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
                    episode_id INTEGER,
                    embedding_json TEXT DEFAULT ''
                )
                """
            )
            cols = {row[1] for row in conn.execute("PRAGMA table_info(edges)").fetchall()}
            if "embedding_json" not in cols:
                conn.execute("ALTER TABLE edges ADD COLUMN embedding_json TEXT DEFAULT ''")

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
        embedding: Optional[Sequence[float]] = None,
    ) -> int:
        ts = now or time.time()
        emb_json = json.dumps([round(float(x), 5) for x in embedding[:64]]) if embedding else ""
        with self._connect() as conn:
            dup = conn.execute(
                "SELECT id FROM edges WHERE subject = ? AND relation = ? AND obj = ? AND invalid_at IS NULL",
                (subject, relation, obj),
            ).fetchone()
            if dup:
                return int(dup[0])

            is_exclusive = exclusive or relation in EXCLUSIVE_RELATIONS or relation.startswith("feels_about:")
            if is_exclusive:
                conn.execute(
                    "UPDATE edges SET invalid_at = ? WHERE subject = ? AND relation = ? AND invalid_at IS NULL",
                    (ts, subject, relation),
                )

            cur = conn.execute(
                """
                INSERT INTO edges (subject, relation, obj, fact_text, salience, valid_at, invalid_at, episode_id, embedding_json)
                VALUES (?, ?, ?, ?, ?, ?, NULL, ?, ?)
                """,
                (subject, relation, obj, fact_text, salience, ts, episode_id, emb_json),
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
        embedding: Optional[Sequence[float]] = None,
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
                embedding=embedding,
            )
        return episode_id

    async def search(
        self,
        query: str,
        limit: int = 6,
        include_invalidated: bool = False,
        query_embedding: Optional[Sequence[float]] = None,
    ) -> list[Fact]:
        tokens = set(re.findall(r"[a-z0-9]{2,}", query.lower()))
        q_emb = list(query_embedding[:64]) if query_embedding else None
        where = "" if include_invalidated else "WHERE invalid_at IS NULL"
        with self._connect() as conn:
            rows = conn.execute(
                f"SELECT id, subject, relation, obj, fact_text, salience, valid_at, invalid_at, episode_id, embedding_json "
                f"FROM edges {where} ORDER BY id DESC LIMIT 250"
            ).fetchall()

        now = time.time()
        scored: list[tuple[float, Fact]] = []
        for r in rows:
            fact = Fact(*r[:9])
            fact_tokens = set(re.findall(r"[a-z0-9]{2,}", fact.fact_text.lower()))
            overlap = len(tokens & fact_tokens) / max(1, len(tokens)) if tokens else 0.0
            sem_sim = 0.0
            if q_emb and r[9]:
                try:
                    sem_sim = max(0.0, _cosine_sim(q_emb, json.loads(r[9])))
                except Exception:
                    sem_sim = 0.0
            age_hours = max(0.0, (now - fact.valid_at) / 3600.0)
            recency = 1.0 / (1.0 + age_hours / 24.0)
            active_bonus = 0.15 if fact.invalid_at is None else -0.10
            relevance = (0.45 * sem_sim + 0.25 * overlap) if sem_sim > 0 else (0.55 * overlap)
            score = relevance + 0.20 * fact.salience + 0.15 * recency + active_bonus
            scored.append((score, fact))

        scored.sort(key=lambda x: x[0], reverse=True)
        top = [f for _, f in scored[:limit]]

        # 1-hop entity neighbor boost: surface one connected fact sharing a non-generic entity
        if top and len(top) < limit:
            seen_ids = {f.id for f in top}
            anchor_objs = {f.obj for f in top[:2] if f.obj and f.obj not in ("User", "Nora", "likes", "dislikes")}
            for _, f in scored[limit:]:
                if f.id not in seen_ids and (f.subject in anchor_objs or f.obj in anchor_objs):
                    top.append(f)
                    seen_ids.add(f.id)
                    if len(top) >= limit:
                        break
        return top

    async def invalidate_fact(self, fact_id: Any) -> bool:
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


def _dt_to_ts(dt: Any) -> Optional[float]:
    if dt is None:
        return None
    if isinstance(dt, (int, float)):
        return float(dt)
    if isinstance(dt, datetime):
        return dt.timestamp()
    return None


class GraphitiMemoryAdapter(BaseTemporalMemory):
    """Real getzep/graphiti (v1.0+) temporal knowledge graph adapter.

    Supports:
    - `driver_kind="relate"` -> embedded local RelateDriver (`data/graphiti_relate.db`), zero Docker, zero cloud!
    - `driver_kind="neo4j"`  -> Neo4j / AuraDB Free via NEO4J_URI / NEO4J_USER / NEO4J_PASSWORD.

    Uses GeminiClient + GeminiEmbedder (gemini-embedding-001) + GeminiRerankerClient + custom cognitive ontology.
    """

    def __init__(
        self,
        *,
        data_dir: Path,
        api_key: str,
        llm_model: str,
        embedding_model: str = "gemini-embedding-001",
        driver_kind: str = "relate",
        group_id: str = "nora",
        neo4j_uri: str = "",
        neo4j_user: str = "neo4j",
        neo4j_password: str = "",
    ):
        try:
            from graphiti_core import Graphiti  # type: ignore
            from graphiti_core.cross_encoder.gemini_reranker_client import GeminiRerankerClient  # type: ignore
            from graphiti_core.embedder.gemini import GeminiEmbedder, GeminiEmbedderConfig  # type: ignore
            from graphiti_core.llm_client.config import LLMConfig  # type: ignore
            from graphiti_core.llm_client.gemini_client import GeminiClient  # type: ignore
            from graphiti_core.llm_client.llm_runtime import LLMRuntime  # type: ignore
            from graphiti_core.llm_client.prompt_config import LLMTransport  # type: ignore
        except ImportError as exc:
            raise RuntimeError(
                "graphiti-core[google-genai,relate] is not installed. Run "
                "`pip install 'graphiti-core[google-genai,relate]'` or use MEMORY_BACKEND=local_graph."
            ) from exc

        self.group_id = group_id
        self.driver_kind = driver_kind
        self._episode_counter = 0
        self._initialized = False

        if driver_kind == "neo4j" and neo4j_uri:
            from graphiti_core.driver.neo4j_driver import Neo4jDriver  # type: ignore

            driver = Neo4jDriver(uri=neo4j_uri, user=neo4j_user, password=neo4j_password)
        else:
            from graphiti_core.driver.relate_driver import RelateDriver  # type: ignore

            db_file = Path(data_dir) / "graphiti_relate.db"
            db_file.parent.mkdir(parents=True, exist_ok=True)
            driver = RelateDriver(database=str(db_file))
            self.driver_kind = "relate"

        llm_cfg = LLMConfig(api_key=api_key, model=llm_model, small_model=llm_model)
        transport = LLMTransport(GeminiClient(config=llm_cfg), models=[llm_model])
        embedder = GeminiEmbedder(
            config=GeminiEmbedderConfig(
                api_key=api_key,
                embedding_model=embedding_model,
                embedding_dim=3072,
            )
        )
        reranker = GeminiRerankerClient(config=llm_cfg)

        self._graphiti = Graphiti(
            graph_driver=driver,
            llm_runtime=LLMRuntime(model=transport.model(llm_model)),
            embedder=embedder,
            cross_encoder=reranker,
        )

    async def _ensure_indices(self) -> None:
        if not self._initialized:
            await self._graphiti.build_indices_and_constraints()
            self._initialized = True

    @staticmethod
    def _edge_to_fact(edge: Any) -> Fact:
        valid_ts = _dt_to_ts(getattr(edge, "valid_at", None)) or _dt_to_ts(getattr(edge, "created_at", None)) or time.time()
        invalid_ts = _dt_to_ts(getattr(edge, "invalid_at", None))
        return Fact(
            id=str(getattr(edge, "uuid", "")),
            subject=str(getattr(edge, "source_node_uuid", "entity")),
            relation=str(getattr(edge, "name", "related_to")),
            obj=str(getattr(edge, "target_node_uuid", "entity")),
            fact_text=str(getattr(edge, "fact", "")),
            salience=0.78,
            valid_at=valid_ts,
            invalid_at=invalid_ts,
            episode_id=None,
        )

    async def add_episode(
        self,
        source: str,
        content: str,
        role: str = "user",
        salience: float = 0.5,
        extracted_facts: Optional[list[dict[str, Any]]] = None,
        embedding: Optional[Sequence[float]] = None,
    ) -> int:
        await self._ensure_indices()
        from graphiti_core.nodes import EpisodeType  # type: ignore

        speaker = "User" if role == "user" else "Nora"
        self._episode_counter += 1
        try:
            await self._graphiti.add_episode(
                name=f"{source}_{int(time.time())}_{self._episode_counter}",
                episode_body=f"{speaker}: {content}",
                source=EpisodeType.message,
                source_description=source,
                reference_time=datetime.now(timezone.utc),
                entity_types=GRAPHITI_ENTITY_TYPES,
                group_id=self.group_id,
            )
        except Exception as exc:
            logger.warning("Graphiti add_episode failed: %s", exc)
        return self._episode_counter

    async def search(
        self,
        query: str,
        limit: int = 6,
        include_invalidated: bool = False,
        query_embedding: Optional[Sequence[float]] = None,
    ) -> list[Fact]:
        await self._ensure_indices()
        try:
            res = await self._graphiti.search(
                query=query,
                group_ids=[self.group_id],
                limit=max(limit * 2, 10),
                query_vector=list(query_embedding) if query_embedding else None,
            )
            edges = getattr(res, "edges", res) or []
        except Exception:
            return []

        facts: list[Fact] = []
        for edge in edges:
            f = self._edge_to_fact(edge)
            if not f.fact_text:
                continue
            if f.invalid_at is not None and not include_invalidated:
                continue
            facts.append(f)
            if len(facts) >= limit:
                break
        return facts

    async def invalidate_fact(self, fact_id: Any) -> bool:
        await self._ensure_indices()
        try:
            from graphiti_core.edges import EntityEdge  # type: ignore

            edge = await EntityEdge.get_by_uuid(self._graphiti.driver, str(fact_id))
            if edge and getattr(edge, "invalid_at", None) is None:
                edge.invalid_at = datetime.now(timezone.utc)
                await edge.save(self._graphiti.driver)
                return True
        except Exception:
            return False
        return False

    async def associative_sample(self, k: int = 2) -> list[Fact]:
        pool = await self.search("beliefs goals feelings style preferences ideas", limit=10, include_invalidated=False)
        if len(pool) <= k:
            return pool
        return random.sample(pool, k=k)

    async def snapshot(self) -> dict[str, Any]:
        await self._ensure_indices()
        try:
            from graphiti_core.edges import EntityEdge  # type: ignore

            all_edges = await EntityEdge.get_by_group_ids(self._graphiti.driver, [self.group_id], limit=40)
            all_facts = [self._edge_to_fact(e) for e in all_edges if getattr(e, "fact", "")]
        except Exception:
            all_facts = await self.search("beliefs goals memories user preferences", limit=20, include_invalidated=True)

        active = [f.to_dict() for f in all_facts if f.invalid_at is None][:20]
        invalidated = [f.to_dict() for f in all_facts if f.invalid_at is not None][:10]
        return {
            "backend": f"graphiti ({self.driver_kind})",
            "episode_count": max(self._episode_counter, len(all_facts)),
            "entity_count": len(active) + len(invalidated),
            "active_facts": active,
            "invalidated_facts": invalidated,
        }

    async def close(self) -> None:
        try:
            await self._graphiti.close()
        except Exception:
            pass
