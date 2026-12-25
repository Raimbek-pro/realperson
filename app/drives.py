from __future__ import annotations

import json
import sqlite3
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Dict, Tuple


def _clamp(value: float, lo: float = 0.0, hi: float = 1.0) -> float:
    return max(lo, min(hi, round(value, 4)))


@dataclass
class DriveState:
    """Continuous homeostatic state vector D(t).

    - energy:    higher is better (decays over time and with thinking)
    - boredom:   lower is better (rises when idle/predictable)
    - curiosity: moderate tension that motivates exploration/questions
    - social:    lower is better (rises when isolated from the user)
    - coherence: higher is better (drops on unresolved contradictions)
    """

    energy: float = 0.78
    boredom: float = 0.20
    curiosity: float = 0.35
    social: float = 0.25
    coherence: float = 0.85
    last_updated: float = 0.0

    # Homeostatic setpoints (target equilibrium)
    TARGETS = {
        "energy": 0.75,
        "boredom": 0.15,
        "curiosity": 0.25,
        "social": 0.20,
        "coherence": 0.88,
    }

    # Priority weights for free-energy / deviation scoring
    WEIGHTS = {
        "energy": 1.4,
        "boredom": 1.1,
        "curiosity": 1.0,
        "social": 1.15,
        "coherence": 1.25,
    }

    # Expected state delta for each autonomous action
    ACTION_EFFECTS: Dict[str, Dict[str, float]] = None  # populated below

    def apply_entropy(self, elapsed_seconds: float) -> "DriveState":
        if elapsed_seconds <= 0:
            return self
        mins = elapsed_seconds / 60.0
        # Gentle, realistic drift so a 45s-2m tick visibly moves the needle
        self.energy = _clamp(self.energy - 0.008 * mins)
        self.boredom = _clamp(self.boredom + 0.035 * mins)
        self.curiosity = _clamp(self.curiosity + 0.020 * mins)
        self.social = _clamp(self.social + 0.028 * mins)
        self.coherence = _clamp(self.coherence - 0.004 * mins)
        self.last_updated = time.time()
        return self

    def deviation(self, state_dict: Dict[str, float] | None = None) -> float:
        s = state_dict or self.as_vector()
        total = 0.0
        for key, target in self.TARGETS.items():
            weight = self.WEIGHTS[key]
            diff = s[key] - target
            # Only penalize being in the "worse" direction (e.g. too low energy, too high boredom)
            if key in ("energy", "coherence") and diff < 0:
                total += weight * (diff ** 2)
            elif key in ("boredom", "curiosity", "social") and diff > 0:
                total += weight * (diff ** 2)
            else:
                total += 0.1 * weight * (diff ** 2)
        return round(total, 5)

    def select_action(self) -> Tuple[str, Dict[str, float]]:
        """Active-inference style action selection: pick the action that minimizes expected deviation."""
        current = self.as_vector()
        scores: Dict[str, float] = {}
        for action, deltas in ACTION_EFFECTS.items():
            # Hard guard: don't reach out if energy is depleted
            if action == "reach_out" and self.energy < 0.25:
                continue
            projected = {k: _clamp(current[k] + deltas.get(k, 0.0)) for k in current}
            # Improvement = current deviation - projected deviation
            scores[action] = round(self.deviation(current) - self.deviation(projected), 5)

        best_action = max(scores, key=scores.get)
        return best_action, scores

    def apply_action(self, action: str) -> "DriveState":
        deltas = ACTION_EFFECTS.get(action, {})
        for k, d in deltas.items():
            setattr(self, k, _clamp(getattr(self, k) + d))
        self.last_updated = time.time()
        return self

    def on_user_message(self, text: str) -> "DriveState":
        length_factor = min(1.0, len(text) / 140.0)
        self.social = _clamp(self.social - 0.30)
        self.boredom = _clamp(self.boredom - 0.22 - 0.10 * length_factor)
        self.curiosity = _clamp(self.curiosity + (0.12 if "?" in text else 0.04))
        self.energy = _clamp(self.energy - 0.03)
        self.last_updated = time.time()
        return self

    def on_sleep(self) -> "DriveState":
        self.energy = _clamp(max(self.energy, 0.88))
        self.coherence = _clamp(self.coherence + 0.20)
        self.boredom = _clamp(self.boredom - 0.10)
        self.last_updated = time.time()
        return self

    def mood_label(self) -> str:
        if self.energy < 0.28:
            return "drained / quiet"
        if self.boredom > 0.72:
            return "restless / bored"
        if self.social > 0.70:
            return "wanting company"
        if self.curiosity > 0.68:
            return "intrigued / analytical"
        if self.coherence < 0.55:
            return "conflicted / sorting thoughts"
        return "calm / grounded"

    def as_vector(self) -> Dict[str, float]:
        return {
            "energy": self.energy,
            "boredom": self.boredom,
            "curiosity": self.curiosity,
            "social": self.social,
            "coherence": self.coherence,
        }

    def to_dict(self) -> Dict[str, object]:
        d = asdict(self)
        d["mood"] = self.mood_label()
        d["tension"] = self.deviation()
        return d


ACTION_EFFECTS: Dict[str, Dict[str, float]] = {
    "rest": {"energy": +0.28, "boredom": +0.04, "coherence": +0.05},
    "associative_drift": {"energy": -0.05, "boredom": -0.26, "curiosity": +0.06},
    "form_question": {"energy": -0.06, "boredom": -0.14, "curiosity": -0.24},
    "reflect": {"energy": -0.07, "coherence": +0.22, "boredom": -0.06},
    "reach_out": {"energy": -0.08, "social": -0.34, "boredom": -0.16, "curiosity": -0.08},
    "journal": {"energy": -0.05, "coherence": +0.12, "boredom": -0.12},
}
DriveState.ACTION_EFFECTS = ACTION_EFFECTS


class DriveStore:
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
                CREATE TABLE IF NOT EXISTS drive_state (
                    id INTEGER PRIMARY KEY CHECK (id = 1),
                    payload TEXT NOT NULL
                )
                """
            )
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS tick_log (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    ts REAL NOT NULL,
                    action TEXT NOT NULL,
                    thought TEXT NOT NULL,
                    mood TEXT NOT NULL,
                    drives_json TEXT NOT NULL
                )
                """
            )

    def load(self) -> DriveState:
        with self._connect() as conn:
            row = conn.execute("SELECT payload FROM drive_state WHERE id = 1").fetchone()
        if not row:
            state = DriveState(last_updated=time.time())
            self.save(state)
            return state
        data = json.loads(row[0])
        return DriveState(
            energy=data.get("energy", 0.78),
            boredom=data.get("boredom", 0.20),
            curiosity=data.get("curiosity", 0.35),
            social=data.get("social", 0.25),
            coherence=data.get("coherence", 0.85),
            last_updated=data.get("last_updated", time.time()),
        )

    def save(self, state: DriveState) -> None:
        payload = json.dumps(asdict(state))
        with self._connect() as conn:
            conn.execute(
                "INSERT INTO drive_state (id, payload) VALUES (1, ?) "
                "ON CONFLICT(id) DO UPDATE SET payload = excluded.payload",
                (payload,),
            )

    def log_tick(self, action: str, thought: str, state: DriveState) -> None:
        with self._connect() as conn:
            conn.execute(
                "INSERT INTO tick_log (ts, action, thought, mood, drives_json) VALUES (?, ?, ?, ?, ?)",
                (time.time(), action, thought, state.mood_label(), json.dumps(state.as_vector())),
            )

    def recent_ticks(self, limit: int = 25) -> list[dict]:
        with self._connect() as conn:
            rows = conn.execute(
                "SELECT id, ts, action, thought, mood, drives_json FROM tick_log ORDER BY id DESC LIMIT ?",
                (limit,),
            ).fetchall()
        return [
            {
                "id": r[0],
                "ts": r[1],
                "action": r[2],
                "thought": r[3],
                "mood": r[4],
                "drives": json.loads(r[5]),
            }
            for r in rows
        ]
