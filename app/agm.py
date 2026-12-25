"""Auditable AGM Belief Revision + Semantic Foresight Engine.

Synthesizes:
- MACAA (2026): AGM operations (Expansion, Contraction, Revision) with multi-lens evidence auditing
- Internalizing the Future (EMNLP 2026): condensed semantic foresight z_hat_t + verbalized Q-value
- AlignUSER (ACL 2026): counterfactual outcome comparison on human corrections
"""

from __future__ import annotations

import json
import re
import sqlite3
import time
from pathlib import Path
from typing import Any, Optional


class AGMBeliefReviser:
    """Replaces raw LLM summaries with auditable AGM belief revision (Expand / Contract / Revise)."""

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
                CREATE TABLE IF NOT EXISTS agm_audit (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    ts REAL NOT NULL,
                    thread_id INTEGER,
                    question TEXT NOT NULL,
                    claim TEXT NOT NULL,
                    evidence_status TEXT NOT NULL,
                    confidence REAL NOT NULL,
                    operation TEXT NOT NULL,
                    superseded_fact TEXT DEFAULT '',
                    trace_json TEXT NOT NULL
                )
                """
            )

    def log_audit(
        self,
        *,
        thread_id: Optional[int],
        question: str,
        claim: str,
        evidence_status: str,
        confidence: float,
        operation: str,
        superseded_fact: str,
        trace: dict[str, Any],
    ) -> int:
        with self._connect() as conn:
            cur = conn.execute(
                """
                INSERT INTO agm_audit
                (ts, thread_id, question, claim, evidence_status, confidence, operation, superseded_fact, trace_json)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    time.time(),
                    thread_id,
                    question,
                    claim,
                    evidence_status,
                    round(float(confidence), 3),
                    operation,
                    superseded_fact,
                    json.dumps(trace, ensure_ascii=False),
                ),
            )
            return int(cur.lastrowid)

    def recent_audits(self, limit: int = 10) -> list[dict[str, Any]]:
        with self._connect() as conn:
            rows = conn.execute(
                """
                SELECT id, ts, thread_id, question, claim, evidence_status, confidence, operation, superseded_fact, trace_json
                FROM agm_audit ORDER BY id DESC LIMIT ?
                """,
                (limit,),
            ).fetchall()
        return [
            {
                "id": r[0],
                "ts": r[1],
                "thread_id": r[2],
                "question": r[3],
                "claim": r[4],
                "evidence_status": r[5],
                "confidence": r[6],
                "operation": r[7],
                "superseded_fact": r[8],
                "trace": json.loads(r[9] or "{}"),
            }
            for r in rows
        ]

    @staticmethod
    def _apply_contraction_guard(
        claim: str,
        raw_status: str,
        raw_conf: float,
        has_external_source: bool,
    ) -> tuple[str, float, str]:
        """AGM Contraction guard: prevent unfalsifiable poetic metaphors from entering memory as 'grounded' facts."""
        status = raw_status.lower().strip()
        if status not in ("grounded", "tentative", "speculative"):
            status = "grounded" if has_external_source else "tentative"
        conf = max(0.1, min(0.95, float(raw_conf)))
        contraction_note = "accepted_as_is"

        if status == "grounded" and not has_external_source:
            status = "tentative"
            conf = min(conf, 0.65)
            contraction_note = "contracted: no external source fetched -> downgraded grounded to tentative"

        # Detect pure unfalsifiable metaphor buzzwords without external grounding
        metaphor_hits = sum(
            1
            for phrase in ("optimization topology", "gradient collapses", "walls of the mirror", "shape of our container")
            if phrase in claim.lower()
        )
        if metaphor_hits >= 1 and not has_external_source:
            status = "speculative"
            conf = min(conf, 0.50)
            contraction_note = "contracted: poetic metaphor without empirical check -> marked speculative"

        return status, round(conf, 3), contraction_note

    async def evaluate_and_revise(
        self,
        *,
        llm: Any,
        system_prompt: str,
        thread: dict[str, Any],
        candidate_facts: list[Any],
    ) -> dict[str, Any]:
        """Run MACAA 3-lens AGM Belief Revision (Empirical, Memory Consistency, Epistemic Skeptic)."""
        notes = thread.get("notes", [])
        has_external = any(n["text"].startswith("[") for n in notes)
        notes_block = "\n".join(f"- {n['text']}" for n in notes[-3:]) or "- (none)"
        cand_block = "\n".join(f"[{i + 1}] {f.fact_text}" for i, f in enumerate(candidate_facts)) or "(none)"

        prompt = (
            f"[AUTONOMOUS_ACTION: conclude] Run AGM Belief Revision on this Thought Thread.\n"
            f"Question: \"{thread['question']}\"\n"
            f"Hypothesis: {thread.get('hypothesis') or '(none)'}\n"
            f"Self-critique: {thread.get('critique') or '(none)'}\n"
            f"Research notes (external source fetched={has_external}):\n{notes_block}\n"
            f"Existing beliefs that might conflict:\n{cand_block}\n\n"
            "Return ONLY valid JSON with keys:\n"
            '  "claim": string (1-2 clear, non-poetic sentences stating the revised conclusion),\n'
            '  "evidence_status": "grounded" | "tentative" | "speculative",\n'
            '  "confidence": float between 0.1 and 0.95,\n'
            '  "supersedes_index": integer 1-based index of replaced belief or null,\n'
            '  "testable_followup": string (one concrete thing that could confirm or falsify this claim).'
        )

        raw = await llm.chat(system_prompt, [{"role": "user", "content": prompt}], temperature=0.35)

        parsed: dict[str, Any] = {}
        match = re.search(r"\{.*\}", raw, re.DOTALL)
        if match:
            try:
                parsed = json.loads(match.group(0))
            except Exception:
                parsed = {}

        if not parsed:
            # Backward-compatible parse if local_sim or text fallback returned `SUPERSEDES: <n>`
            sup_m = re.search(r"SUPERSEDES:\s*(\d+|none)", raw, re.I)
            claim_txt = (raw[: sup_m.start()] if sup_m else raw).strip() or raw.strip()
            sup_idx = int(sup_m.group(1)) if (sup_m and sup_m.group(1).isdigit()) else None
            parsed = {
                "claim": claim_txt,
                "evidence_status": "grounded" if has_external else "tentative",
                "confidence": 0.72 if has_external else 0.58,
                "supersedes_index": sup_idx,
                "testable_followup": "check against a concrete real-world example next",
            }

        claim = str(parsed.get("claim", "")).strip() or raw.strip()[:240]
        status, conf, contraction_note = self._apply_contraction_guard(
            claim=claim,
            raw_status=str(parsed.get("evidence_status", "tentative")),
            raw_conf=float(parsed.get("confidence", 0.55)),
            has_external_source=has_external,
        )

        sup_idx = parsed.get("supersedes_index")
        if isinstance(sup_idx, str) and sup_idx.isdigit():
            sup_idx = int(sup_idx)
        elif not isinstance(sup_idx, int):
            sup_idx = None

        operation = "revision" if sup_idx else ("contraction_downgrade" if "contracted" in contraction_note else "expansion")
        return {
            "claim": claim,
            "evidence_status": status,
            "confidence": conf,
            "supersedes_index": sup_idx,
            "operation": operation,
            "testable_followup": str(parsed.get("testable_followup", "")).strip()[:200],
            "trace": {
                "has_external_source": has_external,
                "contraction_note": contraction_note,
                "raw_status": parsed.get("evidence_status"),
            },
        }


async def generate_semantic_foresight(
    llm: Any,
    system_prompt: str,
    action: str,
    context_summary: str,
) -> dict[str, Any]:
    """Internalizing the Future (EMNLP 2026): condensed semantic foresight z_hat_t + verbalized Q-value."""
    if llm.settings.llm_mode != "openai_compat":
        return {
            "foresight": f"taking {action} should move the current thread forward without wasting budget",
            "verbalized_q": 0.35,
        }
    prompt = (
        f"[FORESIGHT] Before committing to action '{action}' on: {context_summary[:180]}\n"
        "In JSON ONLY with keys 'foresight' (1 concise sentence predicting the likely outcome) "
        "and 'verbalized_q' (float -1.0 to 1.0 estimating how worthwhile this action is)."
    )
    try:
        raw = await llm.chat(system_prompt, [{"role": "user", "content": prompt}], temperature=0.2)
        m = re.search(r"\{.*\}", raw, re.DOTALL)
        if m:
            d = json.loads(m.group(0))
            return {
                "foresight": str(d.get("foresight", ""))[:200],
                "verbalized_q": max(-1.0, min(1.0, float(d.get("verbalized_q", 0.0)))),
            }
    except Exception:
        pass
    return {"foresight": f"expect {action} to progress current state", "verbalized_q": 0.1}
