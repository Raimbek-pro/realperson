"""Two-Timescale Psychology, Valence–Arousal Affect, and Enacted-Behavior Self-Monitor.

Synthesizes 8 psychology-grounded LLM agent papers:
- PersonaForge (ACL Findings 2026): orthogonal Big Five (OCEAN) traits + high-affordance Inner Workspace
- Deep Persona (2026): 3-layer separation (Core Traits L1 / Latent Beliefs L2 / Surface Expression L3)
- Feeling First, Speaking Second (LREC 2026): Visceral Appraisal separate from Strategic Formulation
- StableMind (2026): Rule B slow trait evolution (drift >= 0.25, conf >= 0.70, n >= 10, clip +/-0.08)
- PMM (2026): Russell Valence-Arousal Ornstein-Uhlenbeck attractor + enacted-behavior self-monitoring
- Emergi-PersonaOS (2026): versioned trait checkpoints with rollback safety
- Elder-Sim (2026): psychometric stability tracking (drift distance from anchor)
- CMU 4-Quadrant Taxonomy (2025): anti-character-hallucination guard
"""

from __future__ import annotations

import json
import math
import re
import sqlite3
import time
from pathlib import Path
from typing import Any, Dict, List, Optional

DEFAULT_OCEAN: Dict[str, float] = {
    "openness": 0.82,
    "conscientiousness": 0.65,
    "extraversion": 0.48,
    "agreeableness": 0.64,
    "neuroticism": 0.28,
}

BANNED_OPENERS = (
    "that's a really good point.",
    "that's a really good point,",
    "that's a great point.",
    "that's a great question.",
    "great question!",
    "i'd be happy to help",
    "that's a heavy thought.",
)

ECHO_TICS = (
    r"\bi keep looping (?:on|between)\b",
    r"\bkeeping me looping\b",
)

BODY_HALLUCINATIONS = (
    "staring out the window",
    "watching the light change",
    "sipping my coffee",
    "holding a mug",
)


def _clamp(v: float, lo: float, hi: float) -> float:
    return max(lo, min(hi, round(float(v), 4)))


class PsychologyEngine:
    def __init__(self, db_path: Path, initial_ocean: Optional[Dict[str, float]] = None):
        self.db_path = db_path
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self.anchor_ocean = dict(initial_ocean or DEFAULT_OCEAN)
        self._init_db()

    def _connect(self) -> sqlite3.Connection:
        return sqlite3.connect(self.db_path)

    def _init_db(self) -> None:
        with self._connect() as conn:
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS psych_state (
                    id INTEGER PRIMARY KEY CHECK (id = 1),
                    version INTEGER NOT NULL,
                    ocean_json TEXT NOT NULL,
                    affect_json TEXT NOT NULL,
                    accum_json TEXT NOT NULL,
                    stats_json TEXT NOT NULL,
                    updated_at REAL NOT NULL
                )
                """
            )
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS trait_versions (
                    version INTEGER PRIMARY KEY,
                    ts REAL NOT NULL,
                    ocean_json TEXT NOT NULL,
                    reason TEXT NOT NULL
                )
                """
            )
            row = conn.execute("SELECT id FROM psych_state WHERE id = 1").fetchone()
            if not row:
                init_affect = {"valence": 0.18, "arousal": 0.42, "last_appraisal": "calm / attentive"}
                init_accum = {
                    k: {"mu": v, "base": v, "conf": 0.5, "n": 0} for k, v in self.anchor_ocean.items()
                }
                init_stats = {
                    "turns_since_epoch": 0,
                    "epochs_completed": 0,
                    "trait_updates": 0,
                    "monitor_checks": 0,
                    "monitor_interventions": 0,
                }
                now = time.time()
                conn.execute(
                    "INSERT INTO psych_state VALUES (1, 1, ?, ?, ?, ?, ?)",
                    (
                        json.dumps(self.anchor_ocean),
                        json.dumps(init_affect),
                        json.dumps(init_accum),
                        json.dumps(init_stats),
                        now,
                    ),
                )
                conn.execute(
                    "INSERT INTO trait_versions VALUES (1, ?, ?, 'initial anchor')",
                    (now, json.dumps(self.anchor_ocean)),
                )

    def _load(self) -> dict[str, Any]:
        with self._connect() as conn:
            r = conn.execute(
                "SELECT version, ocean_json, affect_json, accum_json, stats_json, updated_at FROM psych_state WHERE id = 1"
            ).fetchone()
        return {
            "version": int(r[0]),
            "ocean": json.loads(r[1]),
            "affect": json.loads(r[2]),
            "accum": json.loads(r[3]),
            "stats": json.loads(r[4]),
            "updated_at": float(r[5]),
        }

    def _save(self, state: dict[str, Any]) -> None:
        with self._connect() as conn:
            conn.execute(
                """
                UPDATE psych_state
                SET version = ?, ocean_json = ?, affect_json = ?, accum_json = ?, stats_json = ?, updated_at = ?
                WHERE id = 1
                """,
                (
                    state["version"],
                    json.dumps(state["ocean"]),
                    json.dumps(state["affect"]),
                    json.dumps(state["accum"]),
                    json.dumps(state["stats"]),
                    time.time(),
                ),
            )

    def appraise_event(
        self,
        *,
        surprise_i1: float,
        affordance_i2: float = 0.0,
        human_reward: float = 0.0,
        user_text: str = "",
        elapsed_seconds: float = 10.0,
    ) -> dict[str, Any]:
        """System 1 (Feeling First + PMM): update Valence-Arousal via Ornstein-Uhlenbeck attractor
        and accumulate fast-scale trait evidence for StableMind Rule B."""
        st = self._load()
        ocean = st["ocean"]
        aff = st["affect"]
        accum = st["accum"]
        stats = st["stats"]

        # Baseline attractor derived from OCEAN traits (PMM / Kuppens dynamics)
        base_valence = 0.25 * (ocean["agreeableness"] - ocean["neuroticism"])
        base_arousal = 0.35 + 0.25 * ocean["openness"]

        # Ornstein-Uhlenbeck exponential pull back toward baseline over elapsed time
        decay = math.exp(-max(0.0, elapsed_seconds) / 1800.0)
        valence = base_valence + decay * (aff["valence"] - base_valence)
        arousal = base_arousal + decay * (aff["arousal"] - base_arousal)

        # Visceral perturbation from real world-model signals & human feedback
        arousal = _clamp(arousal + 1.8 * surprise_i1 + 0.9 * affordance_i2, 0.05, 1.0)
        valence = _clamp(valence + 0.45 * human_reward + (0.08 if surprise_i1 > 0.04 else -0.02), -1.0, 1.0)

        if arousal > 0.72 and valence >= 0:
            label = "energized / intrigued"
        elif arousal > 0.72 and valence < 0:
            label = "tense / alert"
        elif valence < -0.25:
            label = "guarded / reflective"
        elif arousal < 0.30:
            label = "quiet / low-energy"
        else:
            label = "warm / steady"

        aff["valence"] = valence
        aff["arousal"] = arousal
        aff["last_appraisal"] = label

        # Fast-scale belief/trait signal updates (StableMind Layer 2)
        if user_text:
            low = user_text.lower()
            signals: Dict[str, tuple[float, float]] = {}
            if "?" in user_text or any(w in low for w in ("why", "theory", "model", "idea", "think")):
                signals["openness"] = (0.90, 0.78)
            if any(w in low for w in ("plan", "test", "measure", "verify", "benchmark", "rule")):
                signals["conscientiousness"] = (0.85, 0.78)
            if human_reward > 0:
                signals["agreeableness"] = (0.75, 0.80)
            elif human_reward < 0:
                signals["agreeableness"] = (0.45, 0.82)

            for dim, (target_mu, obs_conf) in signals.items():
                slot = accum[dim]
                slot["n"] = int(slot["n"]) + 1
                alpha = 1.0 / min(10, slot["n"] + 2)
                slot["mu"] = round((1.0 - alpha) * slot["mu"] + alpha * target_mu, 4)
                slot["conf"] = round(min(0.95, 0.85 * slot["conf"] + 0.15 * obs_conf), 4)

        stats["turns_since_epoch"] = int(stats["turns_since_epoch"]) + 1
        evolved: list[str] = []
        if stats["turns_since_epoch"] >= 20:
            evolved = self._run_stablemind_rule_b(st)
            stats["turns_since_epoch"] = 0

        self._save(st)
        return {
            "valence": valence,
            "arousal": arousal,
            "appraisal": label,
            "evolved_traits": evolved,
        }

    def _run_stablemind_rule_b(self, st: dict[str, Any], beta: float = 0.35) -> list[str]:
        """StableMind Rule B slow-scale trait evolution:
        Only updates core OCEAN trait tau_k if:
          - Magnitude:  |mu - base| >= 0.25
          - Confidence: conf >= 0.70
          - Count:      n >= 10
        Hard-clipped to Delta in [-0.08, +0.08], versioned in trait_versions (Emergi-PersonaOS).
        """
        ocean = st["ocean"]
        accum = st["accum"]
        stats = st["stats"]
        stats["epochs_completed"] = int(stats["epochs_completed"]) + 1
        changed: list[str] = []

        for dim, slot in accum.items():
            drift = abs(float(slot["mu"]) - float(slot["base"]))
            if drift >= 0.25 and float(slot["conf"]) >= 0.70 and int(slot["n"]) >= 10:
                raw_delta = beta * (float(slot["mu"]) - float(ocean[dim]))
                clipped = max(-0.08, min(0.08, raw_delta))
                ocean[dim] = _clamp(ocean[dim] + clipped, 0.05, 0.95)
                slot["base"] = slot["mu"]
                slot["n"] = 0
                changed.append(f"{dim}:{clipped:+.3f}")
                stats["trait_updates"] = int(stats["trait_updates"]) + 1

        if changed:
            st["version"] = int(st["version"]) + 1
            with self._connect() as conn:
                conn.execute(
                    "INSERT INTO trait_versions (version, ts, ocean_json, reason) VALUES (?, ?, ?, ?)",
                    (st["version"], time.time(), json.dumps(ocean), "StableMind Rule B: " + ", ".join(changed)),
                )
        return changed

    def force_reflection_epoch(self) -> list[str]:
        """Manually trigger a StableMind Rule B epoch check (used by sleep/tests)."""
        st = self._load()
        changed = self._run_stablemind_rule_b(st)
        st["stats"]["turns_since_epoch"] = 0
        self._save(st)
        return changed

    def monitor_and_enforce(
        self,
        reply: str,
        *,
        style_lessons: list[dict[str, Any]],
        user_text: str = "",
    ) -> tuple[str, list[str]]:
        """PMM Enacted-Behavior Self-Monitor + CMU Anti-Hallucination Guard.

        Checks outgoing reply against:
        - banned robotic openers & repetitive echo tics ('I keep looping...')
        - physical-body hallucinations ('staring out the window')
        - explicit sentence limits present in user DPO style lessons
        """
        st = self._load()
        stats = st["stats"]
        stats["monitor_checks"] = int(stats["monitor_checks"]) + 1
        interventions: list[str] = []
        cleaned = reply.strip()

        # 1. Strip robotic assistant openers
        low = cleaned.lower()
        for opener in BANNED_OPENERS:
            if low.startswith(opener):
                rest = cleaned[len(opener):].lstrip(" ,—-")
                if len(rest) >= 12:
                    cleaned = rest[0].upper() + rest[1:] if rest else rest
                    interventions.append(f"stripped_opener:{opener}")
                    break

        # 2. Rewrite repetitive echo tic ("I keep looping on/between...")
        for pat in ECHO_TICS:
            if re.search(pat, cleaned, flags=re.I):
                cleaned = re.sub(pat, "I've been weighing", cleaned, flags=re.I)
                interventions.append("removed_echo_tic")

        # 3. Strip physical-body hallucinations unless the user explicitly mentioned them
        user_low = user_text.lower()
        for phrase in BODY_HALLUCINATIONS:
            if phrase in cleaned.lower() and phrase not in user_low:
                cleaned = re.sub(re.escape(phrase), "sitting idle on this machine", cleaned, flags=re.I)
                interventions.append("blocked_body_hallucination")

        # 4. Enforce explicit sentence-limit constraints distilled from DPO Style Lessons
        max_sents: Optional[int] = None
        for item in style_lessons:
            lesson_low = str(item.get("lesson", "")).lower()
            m = re.search(r"(?:max|strictly|under|at most)\s*(\d+)\s*sentence", lesson_low)
            if m:
                val = int(m.group(1))
                if 1 <= val <= 5:
                    max_sents = val if max_sents is None else min(max_sents, val)

        if max_sents is not None:
            sentences = [s.strip() for s in re.split(r"(?<=[.!?])\s+", cleaned) if s.strip()]
            if len(sentences) > max_sents:
                cleaned = " ".join(sentences[:max_sents])
                interventions.append(f"enforced_max_{max_sents}_sentences")

        if interventions:
            stats["monitor_interventions"] = int(stats["monitor_interventions"]) + 1
        self._save(st)
        return cleaned, interventions

    def prompt_block(self) -> str:
        st = self._load()
        o = st["ocean"]
        a = st["affect"]
        return (
            f"Psychological State (Layer 1 OCEAN v{st['version']} — orthogonal traits, slow-evolving):\n"
            f"- Openness={o['openness']:.2f}, Conscientiousness={o['conscientiousness']:.2f}, "
            f"Extraversion={o['extraversion']:.2f}, Agreeableness={o['agreeableness']:.2f}, Neuroticism={o['neuroticism']:.2f}\n"
            f"- Visceral Affect (Feeling First): valence={a['valence']:+.2f}, arousal={a['arousal']:.2f} ({a['last_appraisal']})\n"
            f"- Self-Monitor Rule: NEVER start with 'That's a good point / heavy thought' and NEVER repeat the tic 'I keep looping'.\n"
        )

    def telemetry(self) -> dict[str, Any]:
        st = self._load()
        o = st["ocean"]
        # Elder-Sim psychometric stability: 1 - mean absolute drift from anchor traits
        mean_drift = sum(abs(o[k] - self.anchor_ocean[k]) for k in self.anchor_ocean) / len(self.anchor_ocean)
        checks = max(1, int(st["stats"]["monitor_checks"]))
        interventions = int(st["stats"]["monitor_interventions"])
        return {
            "version": st["version"],
            "ocean": o,
            "affect": st["affect"],
            "stability_index": round(max(0.0, 1.0 - mean_drift), 4),
            "epochs_completed": st["stats"]["epochs_completed"],
            "trait_updates": st["stats"]["trait_updates"],
            "monitor_checks": st["stats"]["monitor_checks"],
            "monitor_interventions": interventions,
            "raw_compliance_rate": round(1.0 - (interventions / checks), 3) if st["stats"]["monitor_checks"] else 1.0,
        }
