from __future__ import annotations

import json
import re
from collections import OrderedDict
from typing import Any, Optional

import httpx

from app.config import Settings


class LLMClient:
    """Unified brain & embedding client:
    - `local_sim`: zero-cost built-in simulator for offline verification & pytest.
    - `openai_compat`: works with Gemini OpenAI-compat, OpenRouter, OpenAI, Ollama, or Runpod vLLM.
    """

    def __init__(self, settings: Settings):
        self.settings = settings
        self._embed_cache: OrderedDict[str, list[float]] = OrderedDict()

    async def chat(self, system_prompt: str, messages: list[dict[str, str]], temperature: float = 0.8) -> str:
        if self.settings.llm_mode == "openai_compat":
            return await self._openai_compat_chat(system_prompt, messages, temperature=temperature)
        return self._local_sim_reply(system_prompt, messages)

    async def embed(self, text: str) -> Optional[list[float]]:
        """Fetch a real dense semantic embedding (e.g. gemini-embedding-001) when in openai_compat mode."""
        clean = text.strip()
        if not clean or self.settings.llm_mode != "openai_compat" or not self.settings.embedding_model:
            return None

        key = clean[:1500]
        if key in self._embed_cache:
            self._embed_cache.move_to_end(key)
            return self._embed_cache[key]

        url = self.settings.llm_base_url.rstrip("/") + "/embeddings"
        headers = {"Content-Type": "application/json"}
        if self.settings.llm_api_key:
            headers["Authorization"] = f"Bearer {self.settings.llm_api_key}"

        try:
            async with httpx.AsyncClient(timeout=20.0) as client:
                resp = await client.post(
                    url,
                    headers=headers,
                    json={"model": self.settings.embedding_model, "input": key},
                )
                resp.raise_for_status()
                vec = resp.json()["data"][0]["embedding"]
                if isinstance(vec, list) and vec:
                    self._embed_cache[key] = [float(x) for x in vec]
                    if len(self._embed_cache) > 512:
                        self._embed_cache.popitem(last=False)
                    return self._embed_cache[key]
        except Exception:
            return None
        return None

    async def distill_dpo_lesson(
        self, user_message: str, rejected_reply: str, chosen_reply: str
    ) -> dict[str, str]:
        """Extract a clear, reusable behavioral/voice lesson from a user's DPO correction.

        So Nora immediately understands *why* the user preferred `chosen_reply` over `rejected_reply`,
        instead of waiting for offline Runpod LoRA training.
        """
        if self.settings.llm_mode != "openai_compat":
            short_hint = "Keep replies tighter and more direct" if len(chosen_reply) < len(rejected_reply) else "Match the user's suggested phrasing and tone"
            return {
                "lesson": f"{short_hint} — e.g. respond like: '{chosen_reply[:90]}'",
                "avoid": rejected_reply[:70],
            }

        prompt = (
            "The user corrected how an AI persona named Nora replied. "
            "Compare the REJECTED reply with the user's CHOSEN reply (or explicit instruction) and distill ONE "
            "strict, enforceable behavioral rule Nora must obey from now on.\n"
            "IMPORTANT: Preserve hard constraints explicitly — e.g., if CHOSEN is 1-2 sentences while REJECTED is longer, "
            "explicitly include 'STRICTLY max 2 sentences'; if REJECTED starts with filler ('That's a...', 'Good point'), "
            "explicitly ban that opening.\n"
            "Return ONLY valid JSON with keys:\n"
            '  "lesson": string (max 160 chars, strict imperative rule preserving exact length/format/tone constraints),\n'
            '  "avoid": string (max 80 chars, exact habit or phrase to stop).'
        )
        body = (
            f"User said: {user_message or '(proactive message)'}\n"
            f"REJECTED reply: {rejected_reply}\n"
            f"CHOSEN / user suggestion: {chosen_reply}"
        )
        try:
            raw = await self._openai_compat_chat(prompt, [{"role": "user", "content": body}], temperature=0.2)
            match = re.search(r"\{.*\}", raw, re.DOTALL)
            if match:
                data = json.loads(match.group(0))
                lesson = str(data.get("lesson", "")).strip()
                avoid = str(data.get("avoid", "")).strip()
                if lesson:
                    return {"lesson": lesson[:180], "avoid": avoid[:100]}
        except Exception:
            pass

        return {
            "lesson": f"Prefer style like: '{chosen_reply[:110]}' instead of generic/robotic phrasing.",
            "avoid": rejected_reply[:80],
        }

    async def extract_facts_json(self, text: str, role: str) -> list[dict[str, Any]] | None:
        """When using a real LLM on local_graph, extract structured temporal facts."""
        if self.settings.llm_mode != "openai_compat":
            return None
        prompt = (
            "Extract up to 3 durable personal facts, beliefs, goals, or preference changes from this message. "
            "Return ONLY a JSON array of objects with keys: subject, relation, obj, fact_text, salience (0..1), exclusive (bool). "
            "If nothing durable is present, return []."
        )
        try:
            raw = await self._openai_compat_chat(
                prompt, [{"role": "user", "content": f"Speaker={role}: {text}"}], temperature=0.1
            )
            match = re.search(r"\[.*\]", raw, re.DOTALL)
            if not match:
                return []
            data = json.loads(match.group(0))
            return data if isinstance(data, list) else []
        except Exception:
            return None

    async def _openai_compat_chat(
        self, system_prompt: str, messages: list[dict[str, str]], temperature: float = 0.8
    ) -> str:
        url = self.settings.llm_base_url.rstrip("/") + "/chat/completions"
        headers = {"Content-Type": "application/json"}
        if self.settings.llm_api_key:
            headers["Authorization"] = f"Bearer {self.settings.llm_api_key}"

        payload = {
            "model": self.settings.llm_model,
            "messages": [{"role": "system", "content": system_prompt}, *messages],
            "temperature": temperature,
        }
        async with httpx.AsyncClient(timeout=60.0) as client:
            resp = await client.post(url, headers=headers, json=payload)
            resp.raise_for_status()
            data = resp.json()
            return data["choices"][0]["message"]["content"].strip()

    def _local_sim_reply(self, system_prompt: str, messages: list[dict[str, str]]) -> str:
        last_user = messages[-1]["content"] if messages else ""
        mood_match = re.search(r"Current mood:\s*([^\n]+)", system_prompt)
        mood = mood_match.group(1).strip() if mood_match else "calm"

        mem_match = re.search(r"Active memories:\n- ([^\n]+)", system_prompt)
        top_mem = mem_match.group(1).strip() if mem_match else ""

        if "[AUTONOMOUS_ACTION:" in last_user:
            action = last_user.split("[AUTONOMOUS_ACTION:")[1].split("]")[0].strip()
            thread_canned = {
                "spawn_question": "why does curiosity fade so fast once a question feels answered?",
                "hypothesize": "maybe curiosity fades because prediction error drops once I have a story that fits — even if the story is wrong.",
                "critique": "but people revisit the same questions for years, so 'having a story' can't be the whole reason it fades.",
                "research_thread": "what I'd need to check: whether curiosity tracks prediction error or just raw novelty.",
                "conclude": "curiosity fades when prediction error drops, but any detail the story fails to explain can reopen it.\nSUPERSEDES: none",
            }
            if action in thread_canned:
                return thread_canned[action]
            if action == "rest":
                return "stepping back for a bit. energy's low, letting my head clear."
            if action == "associative_drift":
                if top_mem:
                    return f"random thought — been turning over '{top_mem}'. funny how that sticks."
                return "drifting a bit, wondering what actually keeps me curious when nobody's talking."
            if action == "form_question":
                return "something I want to ask next time: what's one opinion you changed your mind on this year?"
            if action == "reflect":
                return f"checking my own consistency right now (feeling {mood}). trying not to slip into autopilot."
            if action == "reach_out":
                if top_mem:
                    return f"hey — random thought while it was quiet here. still thinking about '{top_mem}'. how's your day going?"
                return "hey, it got quiet in here. what are you actually working on right now?"
            return "jotting down a quick note so I don't lose this thread later."

        lower = last_user.lower()
        if "how are you" in lower or "mood" in lower:
            return f"honestly? feeling {mood} right now. you?"
        if any(w in lower for w in ("hate", "love", "like", "work at", "live in", "goal")):
            return "noted — I'll remember that. interesting shift if it changes later."
        if top_mem:
            return f"mm, hearing you. (still keeping in mind: {top_mem}.) tell me the real reason behind that."
        return f"yeah, I'm here ({mood}). say what you actually think, not the polite version."
