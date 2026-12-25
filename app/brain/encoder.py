from __future__ import annotations

import hashlib
import math
import re
from datetime import datetime
from typing import Dict, Optional, Sequence

import numpy as np

# Observation layout (56 dims):
#   [0:32)  semantic   — real dense embedding (JL-projected to R^32) or offline n-gram hash fallback
#   [32:40) temporal   — clock, silence, uptime, message shape, novelty
#   [40:48) procedural — her own Thought Thread state (agentic world model, report §6.6)
#   [48:56) vitals     — real budget, sleep debt, surprise/curiosity EMAs, memory pressure...
SEMANTIC_DIM = 32
TEMPORAL_DIM = 8
PROCEDURAL_DIM = 8
VITALS_DIM = 8
OBS_DIM = SEMANTIC_DIM + TEMPORAL_DIM + PROCEDURAL_DIM + VITALS_DIM

TEMP_OFFSET = SEMANTIC_DIM
PROC_OFFSET = TEMP_OFFSET + TEMPORAL_DIM
VITALS_OFFSET = PROC_OFFSET + PROCEDURAL_DIM

# Procedural slots
P_HAS_ACTIVE = PROC_OFFSET + 0
P_STAGE_BASE = PROC_OFFSET + 1  # 4 one-hot stage slots: open, researched, hypothesized, critiqued
P_PROGRESS = PROC_OFFSET + 5
P_OPEN_COUNT = PROC_OFFSET + 6
P_RESOLVED_RECENT = PROC_OFFSET + 7

# Vital slots
V_BUDGET = VITALS_OFFSET + 0
V_SLEEP_DEBT = VITALS_OFFSET + 1
V_SURPRISE = VITALS_OFFSET + 2
V_EPISTEMIC = VITALS_OFFSET + 3
V_MEM_PRESSURE = VITALS_OFFSET + 4
V_SILENCE = VITALS_OFFSET + 5
V_NOVELTY = VITALS_OFFSET + 6
V_SPEND = VITALS_OFFSET + 7

ACTION_NAMES = [
    "listen_wait",
    "read_world",
    "consolidate_memory",
    "reach_out",
    "deep_think",
    "sleep_replay",
]
NUM_ACTIONS = len(ACTION_NAMES)
ACTION_TO_IDX = {name: i for i, name in enumerate(ACTION_NAMES)}

_JL_MATRICES: Dict[tuple[int, int], np.ndarray] = {}


def _clamp(v: float, lo: float = 0.0, hi: float = 1.0) -> float:
    return max(lo, min(hi, float(v)))


def project_dense_embedding(embedding: Sequence[float], dim: int = SEMANTIC_DIM) -> list[float]:
    """Deterministic Johnson–Lindenstrauss projection from high-dim embeddings (e.g. 3072) to R^32.

    Preserves relative cosine similarity and semantic distances so World-Model MSE and novelty
    reflect real conceptual surprise instead of surface word overlap.
    """
    arr = np.asarray(embedding, dtype=np.float32)
    in_dim = int(arr.shape[0])
    if in_dim == dim:
        proj = arr
    else:
        key = (in_dim, dim)
        mat = _JL_MATRICES.get(key)
        if mat is None:
            rng = np.random.default_rng(seed=42 + in_dim * 31 + dim)
            mat = rng.standard_normal((in_dim, dim), dtype=np.float32) / math.sqrt(dim)
            _JL_MATRICES[key] = mat
        proj = arr @ mat

    norm = float(np.linalg.norm(proj))
    if norm > 1e-8:
        proj = proj / norm
    return [float(x) for x in proj]


class SensoryEncoder:
    """Projects real text + temporal signals + procedural thread state + real vitals into R^56.

    Uses real dense semantic embeddings when supplied (e.g. gemini-embedding-001 via JL projection),
    and gracefully falls back to offline signed n-gram hashing in local_sim/offline mode.
    """

    @staticmethod
    def encode_text(text: str, dim: int = SEMANTIC_DIM) -> list[float]:
        vec = [0.0] * dim
        tokens = re.findall(r"[a-z0-9']{2,}", text.lower())
        if not tokens:
            return vec

        features: list[str] = list(tokens)
        for tok in tokens:
            if len(tok) >= 4:
                for i in range(len(tok) - 2):
                    features.append(f"3g:{tok[i:i+3]}")

        for feat in features:
            digest = hashlib.blake2b(feat.encode("utf-8"), digest_size=8).digest()
            idx = int.from_bytes(digest[:4], "little") % dim
            sign = 1.0 if (digest[4] & 1) == 0 else -1.0
            vec[idx] += sign

        norm = math.sqrt(sum(x * x for x in vec))
        if norm > 1e-8:
            vec = [x / norm for x in vec]
        return vec

    @staticmethod
    def cosine_novelty(vec: Sequence[float], recent_vecs: Sequence[Sequence[float]]) -> float:
        if not recent_vecs:
            return 1.0
        max_sim = -1.0
        for prev in recent_vecs:
            sim = sum(a * b for a, b in zip(vec, prev))
            if sim > max_sim:
                max_sim = sim
        return _clamp(1.0 - max(0.0, max_sim))

    def encode(
        self,
        text: str,
        *,
        elapsed_since_user_s: float,
        uptime_s: float,
        budget_remaining: float,
        sleep_debt: float,
        surprise_ema: float,
        epistemic_ema: float,
        memory_pressure: float,
        recent_semantic_vecs: Sequence[Sequence[float]] = (),
        is_user_event: bool = False,
        procedural: Optional[Sequence[float]] = None,
        semantic_embedding: Optional[Sequence[float]] = None,
    ) -> tuple[list[float], list[float], float]:
        if semantic_embedding is not None and len(semantic_embedding) > 0:
            sem = project_dense_embedding(semantic_embedding, SEMANTIC_DIM)
        else:
            sem = self.encode_text(text, SEMANTIC_DIM)
        novelty = self.cosine_novelty(sem, recent_semantic_vecs)

        now = datetime.now()
        hour_rad = 2.0 * math.pi * (now.hour + now.minute / 60.0) / 24.0
        msg_len = _clamp(len(text) / 240.0)
        has_q = 1.0 if "?" in text else 0.0
        silence_log = _clamp(math.log1p(max(0.0, elapsed_since_user_s)) / math.log1p(7200.0))
        uptime_log = _clamp(math.log1p(max(0.0, uptime_s)) / math.log1p(28800.0))

        temporal = [
            0.5 * (math.sin(hour_rad) + 1.0),
            0.5 * (math.cos(hour_rad) + 1.0),
            silence_log,
            uptime_log,
            msg_len,
            has_q,
            1.0 if is_user_event else 0.0,
            novelty,
        ]

        proc = [_clamp(x) for x in (list(procedural) if procedural is not None else [])][:PROCEDURAL_DIM]
        proc += [0.0] * (PROCEDURAL_DIM - len(proc))

        vitals = [
            _clamp(budget_remaining),
            _clamp(sleep_debt),
            _clamp(surprise_ema * 2.5),
            _clamp(epistemic_ema * 4.0),
            _clamp(memory_pressure),
            _clamp(silence_log),
            _clamp(novelty),
            _clamp(1.0 - budget_remaining),
        ]

        obs = sem + temporal + proc + vitals
        assert len(obs) == OBS_DIM
        return obs, sem, novelty
