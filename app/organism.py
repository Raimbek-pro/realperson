from __future__ import annotations

import asyncio
import json
import re
import time
from pathlib import Path
from typing import Any, Optional

from app.agm import AGMBeliefReviser, generate_semantic_foresight
from app.brain import ACTION_NAMES, NeuralMind
from app.brain.encoder import ACTION_TO_IDX
from app.config import Settings
from app.dataset import DatasetStore
from app.drives import DriveState, DriveStore
from app.environment import (
    append_journal,
    build_environment_block,
    fetch_real_curiosity_item,
    fetch_targeted_item,
    read_recent_journal,
)
from app.llm import LLMClient
from app.memory import BaseTemporalMemory, GraphitiMemoryAdapter, LocalTemporalGraph
from app.psychology import PsychologyEngine
from app.threads import ThreadStore


class Organism:
    """RealPerson v3 Cognitive Architecture.

    Integrates:
    - Titans test-time neural memory (live surprise-gradient + momentum + adaptive decay)
    - WHAM causal ladder (I_1, I_2 affordance, I_3 counterfactual) + Bottleneck Critic V_chi + prioritized replay
    - LHCA hindsight credit + GACA granularity gate + FocalRL repair nodes
    - MAP-Elites / IDEAgent Quality-Diversity Thought Archive (kills echo loops, tracks Yield)
    - MACAA AGM Belief Revision (Expand / Contract / Revise) + Internalizing-the-Future semantic foresight
    - Two-Timescale Psychology (PersonaForge OCEAN + Feeling-First/PMM Valence-Arousal + StableMind Rule B + Self-Monitor)
    - Real getzep/graphiti (embedded RelateDriver or Neo4j) + Smart DPO Style Lessons
    """

    def __init__(self, settings: Settings):
        self.settings = settings
        self.data_dir = Path(settings.data_dir)
        self.data_dir.mkdir(parents=True, exist_ok=True)

        self.persona = self._load_persona(settings.persona_path)
        self.drive_store = DriveStore(self.data_dir / "drives.db")
        self.dataset_store = DatasetStore(self.data_dir / "dataset.db")
        self.threads = ThreadStore(self.data_dir / "threads.db")
        self.agm = AGMBeliefReviser(self.data_dir / "agm_audit.db")
        self.psych = PsychologyEngine(self.data_dir / "psychology.db")
        self.llm = LLMClient(settings)
        self.memory: BaseTemporalMemory = self._init_memory(settings)
        self.mind = NeuralMind(self.data_dir / "neural_mind.pt")

        self._lock = asyncio.Lock()
        self._bg_task: Optional[asyncio.Task] = None
        self._stop_event = asyncio.Event()
        self._seeded = False
        self.started_at = time.time()
        self.last_sleep_at = time.time()
        self.last_user_ts: Optional[float] = None
        self.episodes_since_sleep: int = 0

    # ------------------------------------------------------------------ setup
    def _load_persona(self, path: Path) -> dict[str, Any]:
        if path.exists():
            return json.loads(path.read_text(encoding="utf-8"))
        return {
            "name": "Nora",
            "core_identity": "A warm, curious, grounded digital mind.",
            "voice_rules": ["Be concise, warm, and natural."],
            "initial_beliefs": [],
            "initial_goals": [],
        }

    def _init_memory(self, settings: Settings) -> BaseTemporalMemory:
        if settings.memory_backend == "graphiti":
            return GraphitiMemoryAdapter(
                data_dir=self.data_dir,
                api_key=settings.llm_api_key,
                llm_model=settings.llm_model,
                embedding_model=settings.embedding_model,
                driver_kind=settings.graphiti_driver,
                group_id=settings.graphiti_group_id,
                neo4j_uri=settings.neo4j_uri,
                neo4j_user=settings.neo4j_user,
                neo4j_password=settings.neo4j_password,
            )
        return LocalTemporalGraph(self.data_dir / "memory.db")

    @property
    def name(self) -> str:
        return self.persona.get("name", "Nora")

    def _sleep_debt(self, extra_seconds: float = 0.0) -> float:
        return min(1.0, max(0.0, (time.time() - self.last_sleep_at + extra_seconds) / (8.0 * 3600.0)))

    def _memory_pressure(self) -> float:
        return min(1.0, self.episodes_since_sleep / 20.0)

    def _elapsed_since_user(self, extra_seconds: float = 0.0) -> float:
        base = (time.time() - self.last_user_ts) if self.last_user_ts else (time.time() - self.started_at)
        return max(0.0, base + extra_seconds)

    async def ensure_seeded(self) -> None:
        if self._seeded:
            return
        self._seeded = True
        snap = await self.memory.snapshot()
        if snap.get("episode_count", 0) == 0:
            for belief in self.persona.get("initial_beliefs", []):
                await self.memory.add_episode(
                    source="seed_belief",
                    content=belief,
                    role="assistant",
                    salience=0.85,
                    extracted_facts=[
                        {
                            "subject": self.name,
                            "relation": "believes",
                            "obj": belief[:80],
                            "fact_text": f"{self.name} believes: {belief}",
                            "salience": 0.85,
                            "exclusive": False,
                        }
                    ],
                )
            for goal in self.persona.get("initial_goals", []):
                await self.memory.add_episode(
                    source="seed_goal",
                    content=goal,
                    role="assistant",
                    salience=0.82,
                    extracted_facts=[
                        {
                            "subject": self.name,
                            "relation": "goal",
                            "obj": goal[:80],
                            "fact_text": f"{self.name}'s goal: {goal}",
                            "salience": 0.82,
                            "exclusive": False,
                        }
                    ],
                )

        if self.mind.last_obs is None:
            seed_text = self.persona.get("core_identity", "waking up")
            seed_emb = await self.llm.embed(seed_text)
            self.mind.observe_and_learn(
                text=seed_text,
                action_idx=ACTION_TO_IDX["listen_wait"],
                elapsed_since_user_s=0.0,
                uptime_s=0.0,
                sleep_debt=0.0,
                memory_pressure=0.0,
                token_cost=0,
                procedural=self.threads.features(),
                semantic_embedding=seed_emb,
            )

    # ------------------------------------------------------------------ prompt
    @staticmethod
    def _notes_text(thread: dict[str, Any], limit: int = 3) -> str:
        notes = thread.get("notes", [])[-limit:]
        if not notes:
            return ""
        return "Notes so far:\n" + "\n".join(f"- {n['text']}" for n in notes) + "\n"

    def _thread_block(self) -> str:
        active = self.threads.active()
        lines = ["Your own train of thought (MAP-Elites Quality-Diversity Archive — persistent across ticks):"]
        if active:
            lines.append(
                f"- Active question: \"{active['question']}\" (stage: {active['stage']}, cell: {active['niche']}/{active['abstraction']})"
            )
            if active["hypothesis"]:
                lines.append(f"  - Current hypothesis: {active['hypothesis']}")
            if active["critique"]:
                lines.append(f"  - Your own critique of it: {active['critique']}")
            for note in active["notes"][-2:]:
                lines.append(f"  - Note: {note['text']}")
        else:
            lines.append("- No open question right now.")
        others = [t for t in self.threads.open_threads() if not active or t["id"] != active["id"]][:2]
        for t in others:
            lines.append(f"- Also open: \"{t['question']}\" ({t['stage']})")
        resolved = [t for t in self.threads.recent(6) if t["status"] == "resolved"][:1]
        for t in resolved:
            lines.append(f"- Most recent conclusion (\"{t['question']}\"): {t['conclusion']}")
        return "\n".join(lines) + "\n"

    def _style_lessons_block(self) -> str:
        lessons = self.dataset_store.active_style_lessons(limit=5)
        if not lessons:
            return ""
        lines = ["Direct style lessons learned from the user's corrections (FOLLOW THESE STRICTLY):"]
        for item in lessons:
            avoid = f" (Avoid: {item['avoid']})" if item.get("avoid") else ""
            lines.append(f"- {item['lesson']}{avoid}")
        lines.append("Recent preference examples:")
        for item in lessons[:2]:
            lines.append(f"  - Prefer: \"{item['chosen_reply'][:120]}\" | Avoid: \"{item['rejected_reply'][:100]}\"")
        return "\n".join(lines) + "\n\n"

    def _build_system_prompt(
        self,
        active_facts: list[str],
        historical_facts: list[str],
        neural_step: Optional[dict[str, Any]] = None,
    ) -> str:
        rules = "\n".join(f"- {r}" for r in self.persona.get("voice_rules", []))
        active_block = "\n".join(f"- {f}" for f in active_facts) if active_facts else "- (none yet)"
        hist_block = (
            "\nPast/changed facts (no longer current, for continuity):\n" + "\n".join(f"- {f}" for f in historical_facts)
            if historical_facts
            else ""
        )
        env_block = build_environment_block(
            started_at=self.started_at,
            last_user_ts=self.last_user_ts,
            recent_ticks=self.drive_store.recent_ticks(limit=3),
            recent_journal=read_recent_journal(self.data_dir, limit=3),
        )
        tel = self.mind.telemetry()
        surprise = neural_step["surprise"] if neural_step else tel["surprise"]
        epistemic = neural_step["epistemic"] if neural_step else tel["epistemic"]
        credit = tel.get("credit", {})
        titans = tel.get("titans", {})
        plan = tel.get("last_plan") or {}
        plan_line = (
            f"- Current 3-step plan: {' -> '.join(plan['trajectory'])} (conf {plan.get('confidence', 0):.2f})\n"
            if plan.get("trajectory")
            else ""
        )
        return (
            f"You are {self.name}. {self.persona.get('core_identity', '')}\n\n"
            f"Voice rules:\n{rules}\n\n"
            f"{self.psych.prompt_block()}\n"
            f"{self._style_lessons_block()}"
            f"{env_block}\n"
            f"{self._thread_block()}\n"
            f"Real Neural World-Model v3 Telemetry (color your tone naturally; don't recite raw numbers unless asked):\n"
            f"- Current cognitive state: {tel['state_label']} ({tel['embedding_mode']} embeddings)\n"
            f"- WHAM causal signals: I1 surprise={surprise:.4f}, I2 affordance={credit.get('i2_affordance', 0):.4f}, I3 counterfactual={credit.get('i3_counterfactual', 0):.4f}\n"
            f"- Titans fast-weight surprise: {titans.get('associative_surprise', 0):.4f} (updates={titans.get('updates', 0)})\n"
            f"- Epistemic curiosity: {epistemic:.5f} | Real compute budget left: {tel['budget_remaining'] * 100:.1f}%\n"
            f"{plan_line}"
            f"- Updates: WM={tel['wm_updates']}, Policy={tel['policy_updates']}, Dream={tel['dream_updates']}, Bottlenecks={credit.get('bottleneck_count', 0)}\n\n"
            f"Active memories:\n{active_block}"
            f"{hist_block}\n"
        )

    # ------------------------------------------------------------------ helpers
    async def _think(self, system_prompt: str, prompt: str, out: dict[str, Any], temperature: float = 0.8) -> str:
        text = await self.llm.chat(system_prompt, [{"role": "user", "content": prompt}], temperature=temperature)
        out["token_cost"] = out.get("token_cost", 0) + max(40, (len(system_prompt) + len(prompt) + len(text)) // 4)
        return text.strip()

    @staticmethod
    def _clean_question(raw: str) -> str:
        for line in raw.splitlines():
            line = line.strip().strip("\"'`*-• ").strip()
            line = re.sub(r"^(question|open question|q)\s*[:\-]\s*", "", line, flags=re.I).strip("\"' ")
            if len(line) >= 8:
                if len(line) > 320:
                    line = line[:320].rsplit(" ", 1)[0].rstrip(" ,;:-")
                return line if line.endswith("?") else line.rstrip(".!") + "?"
        return ""

    async def _spawn_thread(
        self, system_prompt: str, out: dict[str, Any], origin: str = "self", trigger_text: str = ""
    ) -> dict[str, Any]:
        stepping_hint = self.threads.next_stepping_stone_hint()
        if trigger_text:
            prompt = (
                f"[AUTONOMOUS_ACTION: spawn_question] The user's message just surprised your world model: \"{trigger_text}\". "
                "Form ONE concise open question (under 25 words) it makes you genuinely want to work out over time. Reply with only the question."
            )
        else:
            prompt = (
                "[AUTONOMOUS_ACTION: spawn_question] Look at your recent journal, readings, and memories. "
                f"To avoid echo loops, steer toward this under-explored MAP-Elites niche — {stepping_hint}. "
                "Form ONE concise, genuinely distinct open question (under 25 words). Reply with only the question."
            )
        question = self._clean_question(await self._think(system_prompt, prompt, out, temperature=0.85))
        if not question:
            out["thought"] = "tried to form a real question, but nothing concrete came up yet."
            return out

        # IDEAgent lineage anti-echo gate
        q_emb = await self.llm.embed(question)
        div = self.threads.check_diversity(question, embedding=q_emb, threshold=0.78)
        if not div["accepted"]:
            self.threads.record_rejected(
                question,
                reason=f"echo_rejected (sim={div['max_similarity']} to '{div['closest_question'][:60]}')",
                embedding=q_emb,
            )
            out["thought"] = (
                f"caught myself echoing an old question (similarity {div['max_similarity']:.2f}); rejected it to avoid looping."
            )
            out["thread_event"] = "echo_rejected"
            return out

        thread = self.threads.create(question, origin=origin, embedding=q_emb)
        out["thought"] = f"new open question [{thread['niche']}/{thread['abstraction']}]: {question}"
        out["thread_event"] = "spawned"
        out["salience"] = 0.65
        append_journal(self.data_dir, f"thread#{thread['id']}:spawned", question)
        return out

    async def _conclude_thread(self, thread: dict[str, Any], system_prompt: str, out: dict[str, Any]) -> dict[str, Any]:
        q_emb = await self.llm.embed(thread["question"])
        related = await self.memory.search(thread["question"], limit=8, query_embedding=q_emb)
        candidates = [f for f in related if f.invalid_at is None][:4]

        # MACAA AGM Belief Revision (Expand / Contract / Revise)
        agm_res = await self.agm.evaluate_and_revise(
            llm=self.llm,
            system_prompt=system_prompt,
            thread=thread,
            candidate_facts=candidates,
        )
        conclusion = agm_res["claim"]
        status = agm_res["evidence_status"]
        conf = agm_res["confidence"]
        sup_idx = agm_res["supersedes_index"]

        superseded = ""
        if sup_idx is not None:
            idx = sup_idx - 1
            if 0 <= idx < len(candidates) and await self.memory.invalidate_fact(candidates[idx].id):
                superseded = candidates[idx].fact_text

        self.agm.log_audit(
            thread_id=thread["id"],
            question=thread["question"],
            claim=conclusion,
            evidence_status=status,
            confidence=conf,
            operation=agm_res["operation"],
            superseded_fact=superseded,
            trace=agm_res["trace"],
        )

        self.threads.update(thread["id"], conclusion=f"[{status}, conf={conf:.2f}] {conclusion}", status="resolved", resolved_at=time.time())
        out["facts"] = [
            {
                "subject": self.name,
                "relation": f"concluded_{status}",
                "obj": thread["question"][:80],
                "fact_text": f"{self.name} concluded [{status}, conf={conf:.2f}] on '{thread['question']}': {conclusion}",
                "salience": min(0.95, 0.55 + 0.4 * conf),
                "exclusive": False,
            }
        ]
        out["thought"] = (
            f"AGM {agm_res['operation']} [{status}, conf={conf:.2f}] — {conclusion}"
            + (f" (replaces old belief: {superseded})" if superseded else "")
        )
        out["thread_event"] = "resolved"
        out["salience"] = 0.85
        append_journal(self.data_dir, f"thread#{thread['id']}:agm_{status}", out["thought"])
        return out

    # ------------------------------------------------------------------ actions
    async def _execute_action(self, action: str, system_prompt: str) -> dict[str, Any]:
        out: dict[str, Any] = {"thought": "", "token_cost": 0, "facts": [], "salience": 0.45, "thread_event": None}
        active = self.threads.active()
        real_web = self.settings.llm_mode == "openai_compat"

        if action == "listen_wait":
            out["thought"] = "staying quiet and conserving compute while waiting for something genuinely new."
            return out

        if action == "sleep_replay":
            wm_loss = self.mind.sleep_replay_train(epochs=6)
            dream: dict[str, Any] = {}
            for _ in range(3):
                dream = self.mind.dream_train()
            evolved = self.psych.force_reflection_epoch()
            self.last_sleep_at = time.time()
            self.episodes_since_sleep = 0
            trait_note = f"; StableMind traits updated: {', '.join(evolved)}" if evolved else ""
            out["thought"] = (
                f"ran prioritized replay (WM loss {wm_loss:.4f}) and dreamed "
                f"{dream.get('imagined_transitions', 0)} bottleneck-weighted steps{trait_note}."
            )
            append_journal(self.data_dir, "sleep_replay", out["thought"])
            return out

        if action == "deep_think":
            if active is None:
                return await self._spawn_thread(system_prompt, out, origin="self")
            q = active["question"]
            if active["stage"] in ("open", "researched"):
                text = await self._think(
                    system_prompt,
                    f"[AUTONOMOUS_ACTION: hypothesize] Your open question: \"{q}\".\n{self._notes_text(active)}"
                    "Propose your best tentative answer in 1-2 honest, plain sentences. Avoid repetitive poetic jargon.",
                    out,
                )
                self.threads.update(active["id"], hypothesis=text, stage="hypothesized")
                out["thread_event"] = "hypothesized"
                out["thought"] = f"hypothesis on \"{q}\": {text}"
            elif active["stage"] == "hypothesized":
                text = await self._think(
                    system_prompt,
                    f"[AUTONOMOUS_ACTION: critique] Question: \"{q}\"\nYour hypothesis: {active['hypothesis']}\n"
                    "Attack it honestly: what's the strongest concrete counterexample or evidence that would prove it wrong? 1-2 sentences.",
                    out,
                )
                self.threads.update(active["id"], critique=text, stage="critiqued")
                out["thread_event"] = "critiqued"
                out["thought"] = f"self-critique on \"{q}\": {text}"
            else:
                text = await self._think(
                    system_prompt,
                    f"[AUTONOMOUS_ACTION: deep_think] Still on \"{q}\". Hypothesis: {active['hypothesis']}\n"
                    f"Critique: {active['critique']}\nDoes the critique break the hypothesis or refine it? 1-2 sentences.",
                    out,
                )
                self.threads.add_note(active["id"], f"reflection: {text}")
                out["thread_event"] = "reflected"
                out["thought"] = f"turning over \"{q}\": {text}"
            out["salience"] = 0.6
            append_journal(self.data_dir, f"thread#{active['id']}:{out['thread_event']}", text)
            return out

        if action == "read_world":
            if active is not None:
                item = await fetch_targeted_item(active["question"]) if real_web else None
                if item:
                    text = await self._think(
                        system_prompt,
                        f"[AUTONOMOUS_ACTION: research_thread] Your open question: \"{active['question']}\".\n"
                        f"You looked it up (search: '{item['query']}') and read a real Wikipedia summary:\n"
                        f"Title: {item['title']}\nSummary: {item['extract']}\n\n"
                        "In 1-2 concrete sentences: what real fact here helps answer or challenge your question?",
                        out,
                    )
                    self.threads.add_note(active["id"], f"[{item['title']}] {text}")
                    if active["stage"] == "open":
                        self.threads.update(active["id"], stage="researched")
                    out["thread_event"] = "researched"
                    out["thought"] = f"researched \"{active['question']}\" via {item['title']}: {text}"
                    out["facts"] = [
                        {
                            "subject": self.name,
                            "relation": "read_about",
                            "obj": item["title"],
                            "fact_text": f"{self.name} read about {item['title']} while researching '{active['question']}': {text[:120]}",
                            "salience": 0.74,
                            "exclusive": False,
                        }
                    ]
                    out["salience"] = 0.68
                    append_journal(self.data_dir, f"thread#{active['id']}:read:{item['title']}", text)
                else:
                    text = await self._think(
                        system_prompt,
                        f"[AUTONOMOUS_ACTION: research_thread] You tried to research \"{active['question']}\" but couldn't "
                        "reach any external source. In one sentence, note what concrete evidence you'd need.",
                        out,
                    )
                    self.threads.add_note(active["id"], f"unresolved lookup: {text}")
                    out["thread_event"] = "lookup_failed"
                    out["thought"] = f"couldn't find a source for \"{active['question']}\" — {text}"
                return out

            item = await fetch_real_curiosity_item() if real_web else None
            if item:
                text = await self._think(
                    system_prompt,
                    f"[AUTONOMOUS_ACTION: read_world] You read a real Wikipedia summary:\n"
                    f"Title: {item['title']}\nSummary: {item['extract']}\n\n"
                    "Write 1-2 short, genuine sentences on what surprised or interested you about it.",
                    out,
                )
                out["facts"] = [
                    {
                        "subject": self.name,
                        "relation": "read_about",
                        "obj": item["title"],
                        "fact_text": f"{self.name} read about {item['title']}: {text[:120]}",
                        "salience": 0.68,
                        "exclusive": False,
                    }
                ]
                append_journal(self.data_dir, f"read:{item['title']}", text)
            else:
                text = await self._think(
                    system_prompt,
                    "[AUTONOMOUS_ACTION: read_world] Write a 1-2 sentence curious thought about a concrete topic to explore next.",
                    out,
                )
            out["thought"] = text
            return out

        if action == "consolidate_memory":
            if active is not None and active["stage"] == "critiqued":
                return await self._conclude_thread(active, system_prompt, out)
            text = await self._think(
                system_prompt,
                "[AUTONOMOUS_ACTION: consolidate_memory] Connect two of your active memories or recent journal notes in 1-2 short, clear sentences.",
                out,
            )
            append_journal(self.data_dir, "consolidate_memory", text)
            out["thought"] = text
            return out

        if action == "reach_out":
            # Internalizing the Future (EMNLP 2026): generate condensed semantic foresight before reaching out
            context_s = active["question"] if active else "recent journal thoughts"
            foresight = await generate_semantic_foresight(self.llm, system_prompt, "reach_out", context_s)
            if active is not None:
                hyp = f" Your current hypothesis: {active['hypothesis']}." if active["hypothesis"] else ""
                prompt = (
                    f"[AUTONOMOUS_ACTION: reach_out] Foresight: {foresight['foresight']} (Q={foresight['verbalized_q']:.2f}).\n"
                    f"Send the user a short, warm, casual message bringing up the question you're working on: "
                    f"\"{active['question']}\".{hyp} Ask what they think. 1-2 crisp sentences, no repetitive 'looping' tics."
                )
            else:
                prompt = (
                    f"[AUTONOMOUS_ACTION: reach_out] Foresight: {foresight['foresight']}.\n"
                    "Send a short, warm, casual unprompted message to the user grounded in your actual recent reading or journal."
                )
            raw_msg = await self._think(system_prompt, prompt, out)
            monitored, _ = self.psych.monitor_and_enforce(
                raw_msg, style_lessons=self.dataset_store.active_style_lessons(5)
            )
            out["thought"] = monitored
            out["foresight"] = foresight
            return out

        out["thought"] = "(unknown action)"
        return out

    # ------------------------------------------------------------------ public loop
    async def handle_user_message(self, user_text: str) -> dict[str, Any]:
        await self.ensure_seeded()
        async with self._lock:
            elapsed_user = self._elapsed_since_user()
            uptime = max(0.0, time.time() - self.started_at)
            prev_ema = self.mind.surprise_ema

            engagement_feedback = None
            last_turn = self.dataset_store.last_message_source()
            engaged_proactive = bool(
                last_turn
                and last_turn["source"] == "proactive"
                and len(user_text.strip()) >= 8
                and (time.time() - last_turn["ts"]) < 3600.0
            )
            if engaged_proactive and last_turn is not None:
                engagement_feedback = self.mind.apply_human_feedback(
                    reward_delta=0.45,
                    action_idx=ACTION_TO_IDX["reach_out"],
                    obs_t=last_turn.get("obs"),
                    label="proactive_engaged",
                )

            user_emb = await self.llm.embed(user_text)

            step = self.mind.observe_and_learn(
                text=user_text,
                action_idx=ACTION_TO_IDX["listen_wait"],
                elapsed_since_user_s=elapsed_user,
                uptime_s=uptime,
                sleep_debt=self._sleep_debt(),
                memory_pressure=self._memory_pressure(),
                token_cost=0,
                is_user_event=True,
                procedural=self.threads.features(),
                decision_mode="user_event",
                semantic_embedding=user_emb,
                human_reward_bonus=0.15 if len(user_text.strip()) >= 20 else 0.0,
                user_engaged=engaged_proactive or len(user_text.strip()) >= 16,
            )
            self.last_user_ts = time.time()

            # System 1 (Feeling First + PMM): Visceral Appraisal BEFORE Strategic Formulation
            appraisal = self.psych.appraise_event(
                surprise_i1=step["surprise"],
                affordance_i2=step.get("causal", {}).get("i2_affordance", 0.0),
                human_reward=0.45 if engaged_proactive else 0.0,
                user_text=user_text,
                elapsed_seconds=elapsed_user,
            )

            recalled = await self.memory.search(
                user_text, limit=6, include_invalidated=True, query_embedding=user_emb
            )
            active_facts = [f.fact_text for f in recalled if f.invalid_at is None][:5]
            hist_facts = [f.fact_text for f in recalled if f.invalid_at is not None][:2]
            system_prompt = self._build_system_prompt(active_facts, hist_facts, neural_step=step)

            recent = self.dataset_store.recent_messages(limit=6)
            messages: list[dict[str, str]] = []
            for m in recent:
                if m["user_message"]:
                    messages.append({"role": "user", "content": m["user_message"]})
                if m["assistant_reply"]:
                    messages.append({"role": "assistant", "content": m["assistant_reply"]})
            messages.append({"role": "user", "content": user_text})

            # System 2: Strategic Formulation + PMM Behavioral Self-Monitor
            raw_reply = await self.llm.chat(system_prompt, messages)
            reply, interventions = self.psych.monitor_and_enforce(
                raw_reply,
                style_lessons=self.dataset_store.active_style_lessons(6),
                user_text=user_text,
            )
            self.mind.record_token_spend(max(40, (len(system_prompt) + len(user_text) + len(reply)) // 4))

            turn_id = self.dataset_store.record_turn(
                source="chat",
                system_prompt=system_prompt,
                user_message=user_text,
                assistant_reply=reply,
                action_idx=ACTION_TO_IDX["listen_wait"],
                obs=step["obs"],
            )

            salience = min(0.98, max(0.45, 0.50 + step["surprise"] * 2.5))
            llm_facts = (
                None
                if self.settings.memory_backend == "graphiti"
                else await self.llm.extract_facts_json(user_text, role="user")
            )
            await self.memory.add_episode(
                source="chat_user",
                content=user_text,
                role="user",
                salience=salience,
                extracted_facts=llm_facts,
                embedding=user_emb,
            )
            await self.memory.add_episode(source="chat_assistant", content=reply, role="assistant", salience=0.55)
            self.episodes_since_sleep += 2

            spawned = None
            if (
                step["surprise"] > max(0.04, 1.5 * prev_ema)
                and len(user_text) >= 12
                and len(self.threads.open_threads()) < 3
            ):
                out: dict[str, Any] = {"token_cost": 0}
                await self._spawn_thread(system_prompt, out, origin="user", trigger_text=user_text)
                self.mind.record_token_spend(out["token_cost"])
                if out.get("thread_event") == "spawned":
                    spawned = self.threads.active()

            return {
                "turn_id": turn_id,
                "reply": reply,
                "appraisal": appraisal,
                "monitor_interventions": interventions,
                "neural": self.mind.telemetry(),
                "step": {k: v for k, v in step.items() if k != "obs"},
                "engagement_feedback": engagement_feedback,
                "spawned_thread": spawned,
                "recalled_active": active_facts,
                "recalled_historical": hist_facts,
            }

    async def record_feedback(self, turn_id: int, rating: str, ideal_reply: str = "") -> dict[str, Any]:
        """Smart DPO + AlignUSER counterfactual lesson + FocalRL repair + StableMind appraisal."""
        await self.ensure_seeded()
        async with self._lock:
            turn = self.dataset_store.get_turn(turn_id)
            if not turn:
                raise KeyError("Turn not found")

            self.dataset_store.rate_turn(turn_id, rating, ideal_reply)

            action_idx = (
                ACTION_TO_IDX["reach_out"]
                if turn["source"] == "proactive"
                else int(turn.get("action_idx", ACTION_TO_IDX["listen_wait"]))
            )
            reward_delta = 0.60 if rating == "good" else -0.55
            rl_update = self.mind.apply_human_feedback(
                reward_delta=reward_delta,
                action_idx=action_idx,
                obs_t=turn.get("obs"),
                label=rating,
            )
            self.psych.appraise_event(
                surprise_i1=0.05 if rating == "robotic" else 0.01,
                human_reward=reward_delta,
                user_text=ideal_reply or turn["user_message"],
            )

            lesson_info = None
            if rating == "robotic" and ideal_reply.strip():
                distilled = await self.llm.distill_dpo_lesson(
                    user_message=turn["user_message"],
                    rejected_reply=turn["assistant_reply"],
                    chosen_reply=ideal_reply.strip(),
                )
                lesson_id = self.dataset_store.add_style_lesson(
                    turn_id=turn_id,
                    user_message=turn["user_message"],
                    rejected_reply=turn["assistant_reply"],
                    chosen_reply=ideal_reply.strip(),
                    lesson=distilled["lesson"],
                    avoid=distilled.get("avoid", ""),
                )
                lesson_info = {"id": lesson_id, **distilled}

                pref_text = f"User prefers Nora to follow this style rule: {distilled['lesson']}"
                pref_emb = await self.llm.embed(pref_text)
                await self.memory.add_episode(
                    source="dpo_style_lesson",
                    content=pref_text,
                    role="user",
                    salience=0.92,
                    extracted_facts=[
                        {
                            "subject": self.name,
                            "relation": "style_rule",
                            "obj": distilled["lesson"][:80],
                            "fact_text": f"{self.name} style lesson: {distilled['lesson']}",
                            "salience": 0.92,
                            "exclusive": False,
                        }
                    ],
                    embedding=pref_emb,
                )
                append_journal(self.data_dir, "dpo_lesson", distilled["lesson"])

            return {
                "ok": True,
                "rl_update": rl_update,
                "lesson": lesson_info,
                "dataset_stats": self.dataset_store.stats(),
                "style_lessons": self.dataset_store.active_style_lessons(limit=6),
            }

    async def run_thought_tick(
        self, simulated_elapsed_seconds: Optional[float] = None, force_action: Optional[str] = None
    ) -> dict[str, Any]:
        """Autonomous tick: encode -> 3-step EFE + actor -> execute -> Titans/WHAM/LHCA/GACA learn."""
        await self.ensure_seeded()
        async with self._lock:
            extra = float(simulated_elapsed_seconds or 0.0)
            elapsed_user = self._elapsed_since_user(extra)
            uptime = max(0.0, time.time() - self.started_at + extra)
            self.threads.abandon_stale(12 * 3600)

            active_t = self.threads.active()
            pre_text = active_t["question"] if active_t else f"tick idle {int(elapsed_user)}s"
            pre_emb = await self.llm.embed(pre_text)

            obs_pre, _, _ = self.mind.encoder.encode(
                text=pre_text,
                elapsed_since_user_s=elapsed_user,
                uptime_s=uptime,
                budget_remaining=self.mind.budget_remaining,
                sleep_debt=self._sleep_debt(extra),
                surprise_ema=self.mind.surprise_ema,
                epistemic_ema=self.mind.epistemic_ema,
                memory_pressure=self._memory_pressure(),
                recent_semantic_vecs=self.mind.recent_semantic_vecs,
                is_user_event=False,
                procedural=self.threads.features(),
                semantic_embedding=pre_emb,
            )

            decision = self.mind.select_action(obs_pre)
            if force_action:
                if force_action not in ACTION_TO_IDX:
                    raise ValueError(f"unknown action {force_action}")
                decision = {**decision, "action": force_action, "action_idx": ACTION_TO_IDX[force_action], "mode": "forced"}
            action = decision["action"]
            action_idx = decision["action_idx"]

            assoc = await self.memory.associative_sample(k=2)
            system_prompt = self._build_system_prompt([f.fact_text for f in assoc], [])

            out = await self._execute_action(action, system_prompt)
            thought = out["thought"]
            thought_emb = await self.llm.embed(thought) if action != "listen_wait" else pre_emb

            step = self.mind.observe_and_learn(
                text=thought,
                action_idx=action_idx,
                elapsed_since_user_s=elapsed_user,
                uptime_s=uptime,
                sleep_debt=self._sleep_debt(extra),
                memory_pressure=self._memory_pressure(),
                token_cost=out["token_cost"],
                is_user_event=False,
                procedural=self.threads.features(),
                obs_before=obs_pre,
                decision_mode=decision["mode"],
                semantic_embedding=thought_emb,
                thread_resolved=(out.get("thread_event") == "resolved"),
            )
            self.psych.appraise_event(
                surprise_i1=step["surprise"],
                affordance_i2=step.get("causal", {}).get("i2_affordance", 0.0),
                elapsed_seconds=max(10.0, extra),
            )

            log_state = DriveState(
                energy=self.mind.budget_remaining,
                boredom=max(0.0, 1.0 - step["novelty"]),
                curiosity=min(1.0, self.mind.epistemic_ema * 10.0),
                social=min(1.0, elapsed_user / 3600.0),
                coherence=max(0.0, 1.0 - self.mind.surprise_ema),
            )
            self.drive_store.log_tick(action=action, thought=thought, state=log_state)

            if action != "listen_wait":
                await self.memory.add_episode(
                    source=f"tick_{action}",
                    content=thought,
                    role="assistant",
                    salience=min(0.95, out["salience"] + step["surprise"] * 2.0),
                    extracted_facts=out["facts"],
                    embedding=thought_emb,
                )
                self.episodes_since_sleep += 1

            proactive_turn_id = None
            if action == "reach_out":
                proactive_turn_id = self.dataset_store.record_turn(
                    source="proactive",
                    system_prompt=system_prompt,
                    user_message="",
                    assistant_reply=thought,
                    action_idx=action_idx,
                    obs=obs_pre,
                )

            return {
                "action": action,
                "mode": decision["mode"],
                "decision": {k: decision[k] for k in ("probs", "efe", "plans", "epistemic", "actor_weight")},
                "thought": thought,
                "thread_event": out["thread_event"],
                "active_thread": self.threads.active(),
                "proactive_turn_id": proactive_turn_id,
                "neural": self.mind.telemetry(),
                "step": {k: v for k, v in step.items() if k != "obs"},
            }

    async def run_sleep_cycle(self) -> dict[str, Any]:
        """Prioritized replay + bottleneck Dreamer training + StableMind Rule B epoch + JSONL export."""
        await self.ensure_seeded()
        async with self._lock:
            wm_loss = self.mind.sleep_replay_train(epochs=10)
            dream: dict[str, Any] = {}
            for _ in range(5):
                dream = self.mind.dream_train()
            evolved = self.psych.force_reflection_epoch()
            self.last_sleep_at = time.time()
            self.episodes_since_sleep = 0

            snap = await self.memory.snapshot()
            active = [f["fact_text"] for f in snap.get("active_facts", [])[:6]]
            system_prompt = self._build_system_prompt(active, [])
            summary = await self.llm.chat(
                system_prompt,
                [
                    {
                        "role": "user",
                        "content": "[AUTONOMOUS_ACTION: reflect] Sleep consolidation: summarize what actually surprised or mattered to you recently (including your open questions) in 2 short sentences.",
                    }
                ],
                temperature=0.5,
            )
            append_journal(self.data_dir, "sleep_consolidation", summary)
            self.drive_store.log_tick(
                action="sleep_replay",
                thought=summary,
                state=DriveState(energy=self.mind.budget_remaining, coherence=max(0.0, 1.0 - self.mind.surprise_ema)),
            )
            await self.memory.add_episode(
                source="sleep_consolidation", content=summary, role="assistant", salience=0.80, extracted_facts=[]
            )

            export_info = self.dataset_store.export_jsonl(self.data_dir / "training")
            return {
                "summary": summary,
                "wm_replay_loss": round(wm_loss, 5),
                "dream": dream,
                "evolved_traits": evolved,
                "neural": self.mind.telemetry(),
                "psychology": self.psych.telemetry(),
                "export": export_info,
            }

    async def get_state(self) -> dict[str, Any]:
        await self.ensure_seeded()
        return {
            "persona": self.persona,
            "llm_mode": self.settings.llm_mode,
            "llm_model": self.settings.llm_model,
            "embedding_model": self.settings.embedding_model,
            "memory_backend": self.settings.memory_backend,
            "graphiti_driver": self.settings.graphiti_driver,
            "background_loop_enabled": self.settings.enable_background_loop,
            "neural": self.mind.telemetry(),
            "psychology": self.psych.telemetry(),
            "qd_archive": self.threads.qd_archive_summary(),
            "agm_audits": self.agm.recent_audits(limit=6),
            "threads": self.threads.recent(limit=8),
            "style_lessons": self.dataset_store.active_style_lessons(limit=6),
            "memory": await self.memory.snapshot(),
            "ticks": self.drive_store.recent_ticks(limit=20),
            "journal": read_recent_journal(self.data_dir, limit=8),
            "messages": self.dataset_store.recent_messages(limit=40),
            "dataset_stats": self.dataset_store.stats(),
        }

    # ------------------------------------------------------------------ background
    def start_background_loop(self) -> None:
        if not self.settings.enable_background_loop or self._bg_task is not None:
            return
        self._stop_event.clear()
        self._bg_task = asyncio.create_task(self._heartbeat_loop())

    async def stop_background_loop(self) -> None:
        self._stop_event.set()
        if self._bg_task is not None:
            self._bg_task.cancel()
            try:
                await self._bg_task
            except asyncio.CancelledError:
                pass
            self._bg_task = None
        await self.memory.close()

    async def _heartbeat_loop(self) -> None:
        interval = max(15, int(self.settings.heartbeat_seconds))
        while not self._stop_event.is_set():
            try:
                await asyncio.wait_for(self._stop_event.wait(), timeout=interval)
            except asyncio.TimeoutError:
                try:
                    await self.run_thought_tick()
                except Exception:
                    pass
