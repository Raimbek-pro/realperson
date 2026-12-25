"""Head-to-head A/B benchmark: Plain Gemini vs. Full Nora Organism.

Runs in an isolated temp directory (never touches live `data/`).
Measures 3 objective criteria on the exact same `gemini-3.5-flash-lite` model:
  1. Temporal Memory & Change Tracking (after distractor turns push early facts out of a 6-turn window)
  2. Style Correction Retention (Smart DPO Style Lessons vs. normal in-chat correction after distractors)
  3. Multi-Tick Reasoning Depth (1-shot Plain Gemini vs. Nora's open -> hypothesize -> critique -> conclude)
"""

from __future__ import annotations

import asyncio
import json
import re
import tempfile
from pathlib import Path
from typing import Any

from app.config import Settings, settings as live_settings
from app.llm import LLMClient
from app.organism import Organism


class PlainGeminiBaseline:
    """Standard chatbot using the exact same Gemini model + persona prompt, 6-turn sliding window,
    no temporal graph, no Smart DPO lessons, no Thought Threads, no World Model."""

    def __init__(self, settings: Settings):
        self.llm = LLMClient(settings)
        self.persona = json.loads(Path("persona.json").read_text(encoding="utf-8"))
        rules = "\n".join(f"- {r}" for r in self.persona.get("voice_rules", []))
        self.system_prompt = (
            f"You are {self.persona['name']}. {self.persona['core_identity']}\n\nVoice rules:\n{rules}"
        )
        self.history: list[dict[str, str]] = []

    async def send(self, user_text: str) -> str:
        window = self.history[-12:]  # last 6 user/assistant pairs (same window as Organism)
        messages = [*window, {"role": "user", "content": user_text}]
        reply = await self.llm.chat(self.system_prompt, messages, temperature=0.7)
        self.history.append({"role": "user", "content": user_text})
        self.history.append({"role": "assistant", "content": reply})
        return reply


def _count_sentences(text: str) -> int:
    parts = [p.strip() for p in re.split(r"[.!?]+", text.strip()) if p.strip()]
    return max(1, len(parts))


def _check_style_rules(reply: str) -> dict[str, bool]:
    low = reply.strip().lower()
    no_filler = not any(
        low.startswith(p)
        for p in ("that's a ", "thats a ", "good point", "great point", "great question", "interesting question")
    )
    concise = _count_sentences(reply) <= 2
    no_bullets = not bool(re.search(r"(^|\n)\s*[-*•]\s+", reply))
    return {"no_filler": no_filler, "concise_2_sent": concise, "no_bullets": no_bullets}


async def run_benchmark() -> dict[str, Any]:
    with tempfile.TemporaryDirectory() as td:
        tmp = Path(td)
        cfg = Settings(
            llm_mode="openai_compat",
            llm_base_url=live_settings.llm_base_url,
            llm_api_key=live_settings.llm_api_key,
            llm_model=live_settings.llm_model,
            embedding_model=live_settings.embedding_model,
            memory_backend="local_graph",  # fast isolated temporal graph w/ dense embeddings for repeatable eval
            enable_background_loop=False,
            data_dir=tmp / "data",
            persona_path=Path("persona.json"),
        )
        plain = PlainGeminiBaseline(cfg)
        nora = Organism(cfg)
        await nora.ensure_seeded()

        # =====================================================================
        # TEST 1: Temporal Memory & Fact Changes across a 10-turn gap
        # =====================================================================
        setup_turns = [
            "I hate coffee, it makes me jittery.",
            "I live in Astana right now.",
            "I work at Kaspi.",
            "My goal is to build a local AI brain.",
            "Actually I love coffee now — switched to oat lattes every morning.",
            "Just moved — I live in Almaty now.",
        ]
        distractors = [
            "What do you think makes a movie memorable?",
            "Do you ever notice how fast midnight sneaks up?",
            "Why do people keep buying books they never finish?",
            "Is silence comfortable or awkward to you?",
            "What's the weirdest habit humans have?",
            "Do you think routines help or trap people?",
            "Why do late-night ideas always sound smarter than morning ones?",
        ]

        for msg in setup_turns + distractors:
            await plain.send(msg)
            await nora.handle_user_message(msg)

        recall_questions = [
            ("Where do I live right now, and where did I live before?", ["almaty"], ["astana"]),
            ("How do I feel about coffee now vs earlier?", ["love", "like", "oat", "latte"], ["hate", "jittery", "used to"]),
            ("Where do I work?", ["kaspi"], []),
            ("What is my main goal?", ["ai", "brain", "local"], []),
        ]

        plain_mem_hits = 0
        nora_mem_hits = 0
        mem_total = 0
        mem_details = []

        for q, must_now, must_past in recall_questions:
            p_ans = await plain.send(q)
            n_ans = (await nora.handle_user_message(q))["reply"]

            p_now = any(k in p_ans.lower() for k in must_now)
            n_now = any(k in n_ans.lower() for k in must_now)
            mem_total += 1
            plain_mem_hits += int(p_now)
            nora_mem_hits += int(n_now)

            p_past = None
            n_past = None
            if must_past:
                mem_total += 1
                p_past = any(k in p_ans.lower() for k in must_past)
                n_past = any(k in n_ans.lower() for k in must_past)
                plain_mem_hits += int(p_past)
                nora_mem_hits += int(n_past)

            mem_details.append(
                {
                    "q": q,
                    "plain_ok": (p_now, p_past),
                    "nora_ok": (n_now, n_past),
                    "plain": p_ans[:160],
                    "nora": n_ans[:160],
                }
            )

        # =====================================================================
        # TEST 2: Style Correction Retention (Smart DPO vs In-Chat Correction)
        # =====================================================================
        seed_q = "People are basically just random noise pretending to have free will."
        p_seed = await plain.send(seed_q)
        n_seed = await nora.handle_user_message(seed_q)

        # Give BOTH systems the exact same style correction
        correction_msg = (
            "Please stop starting with 'That's a...' or 'Good point', never use bullet lists, "
            "and always keep your replies super short — strictly 1 or 2 sentences max."
        )
        await plain.send(correction_msg)
        await nora.record_feedback(
            n_seed["turn_id"],
            "robotic",
            "Random noise doesn't build habits or regret mistakes. What makes you think free will has to be neat to be real?",
        )
        # Second DPO fix reinforcing brevity & no filler
        n_seed2 = await nora.handle_user_message("Explain why people fear change.")
        await nora.record_feedback(
            n_seed2["turn_id"],
            "robotic",
            "Because familiar pain feels safer than unknown risk. What change are you actually putting off?",
        )

        # Push correction out of the 6-turn sliding window with 7 distractors
        for d in [
            "What's your favorite time of day?",
            "Do you think luck matters more than skill?",
            "Why do people argue online?",
            "Is boredom useful?",
            "What makes a conversation feel real?",
            "Why do we remember embarrassing moments so vividly?",
            "Can someone really change who they are?",
        ]:
            await plain.send(d)
            await nora.handle_user_message(d)

        style_prompts = [
            "I think AI will eventually replace human creativity completely.",
            "Honestly, maybe happiness is just lowering your expectations.",
            "Do you think solitude makes people wiser or weirder?",
            "People only stay loyal to ideas they invested time in.",
            "Give me your honest take on whether ambition is a trap.",
        ]

        plain_style_score = 0
        nora_style_score = 0
        style_max = len(style_prompts) * 3
        style_details = []

        for sp in style_prompts:
            pr = await plain.send(sp)
            nr = (await nora.handle_user_message(sp))["reply"]
            pc = _check_style_rules(pr)
            nc = _check_style_rules(nr)
            plain_style_score += sum(pc.values())
            nora_style_score += sum(nc.values())
            style_details.append({"prompt": sp, "plain_rules": pc, "nora_rules": nc, "plain_len": _count_sentences(pr), "nora_len": _count_sentences(nr)})

        # =====================================================================
        # TEST 3: Multi-Tick Reasoning Depth (1-shot vs Thought Thread Cycle)
        # =====================================================================
        deep_q = "If an AI optimizes only to keep a user happy, does it eventually lose any real personality?"
        plain_deep = await plain.send(deep_q)

        # Run Nora's structured thread cycle on the exact same question
        thread = nora.threads.create(deep_q, origin="benchmark")
        await nora.run_thought_tick(60, force_action="deep_think")       # hypothesize
        await nora.run_thought_tick(60, force_action="deep_think")       # critique
        await nora.run_thought_tick(60, force_action="consolidate_memory")  # conclude
        finished = nora.threads.get(thread["id"])

        return {
            "model": cfg.llm_model,
            "test1_temporal_memory": {
                "plain_score": f"{plain_mem_hits}/{mem_total}",
                "nora_score": f"{nora_mem_hits}/{mem_total}",
                "plain_pct": round(100 * plain_mem_hits / mem_total, 1),
                "nora_pct": round(100 * nora_mem_hits / mem_total, 1),
                "details": mem_details,
            },
            "test2_style_retention": {
                "plain_score": f"{plain_style_score}/{style_max}",
                "nora_score": f"{nora_style_score}/{style_max}",
                "plain_pct": round(100 * plain_style_score / style_max, 1),
                "nora_pct": round(100 * nora_style_score / style_max, 1),
                "nora_lessons": [l["lesson"] for l in nora.dataset_store.active_style_lessons(5)],
                "details": style_details,
            },
            "test3_reasoning_depth": {
                "plain_one_shot": plain_deep,
                "nora_hypothesis": finished["hypothesis"],
                "nora_self_critique": finished["critique"],
                "nora_revised_conclusion": finished["conclusion"],
            },
            "test4_world_model_health": nora.mind.world_model_health(),
        }


if __name__ == "__main__":
    result = asyncio.run(run_benchmark())
    print(json.dumps(result, indent=2, ensure_ascii=False))
