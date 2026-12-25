from __future__ import annotations

import json
import random
from pathlib import Path

import pytest
import torch

from app.brain import ACTION_NAMES, NUM_ACTIONS, OBS_DIM, NeuralMind
from app.brain.encoder import PROC_OFFSET
from app.config import Settings
from app.memory import LocalTemporalGraph
from app.organism import Organism


def _settings(tmp_path: Path) -> Settings:
    return Settings(
        llm_mode="local_sim",
        memory_backend="local_graph",
        enable_background_loop=False,
        data_dir=tmp_path / "data",
        persona_path=Path("persona.json"),
    )


def test_world_model_learns_and_habituates(tmp_path: Path):
    mind = NeuralMind(tmp_path / "mind.pt", token_budget=50_000)
    kwargs = dict(elapsed_since_user_s=10.0, sleep_debt=0.05, memory_pressure=0.05, is_user_event=True)
    mind.observe_and_learn(text="hello again same routine message", action_idx=0, uptime_s=60.0, token_cost=100, **kwargs)

    surprises = []
    for i in range(12):
        step = mind.observe_and_learn(
            text="hello again same routine message", action_idx=0, uptime_s=60.0 + i, token_cost=50, **kwargs
        )
        surprises.append(step["surprise"])

    assert surprises[-1] < surprises[0], f"Expected habituation: {surprises[0]} -> {surprises[-1]}"
    assert mind.world_model.total_updates >= 12 and mind.policy_updates >= 12

    novel = mind.observe_and_learn(
        text="quantum entanglement supernova octopus symphony architecture",
        action_idx=0, uptime_s=80.0, token_cost=50, **kwargs,
    )
    assert novel["surprise"] > surprises[-1]
    assert novel["novelty"] > 0.7

    reloaded = NeuralMind(tmp_path / "mind.pt", token_budget=50_000)
    assert reloaded.world_model.total_updates == mind.world_model.total_updates
    assert reloaded.tokens_spent == mind.tokens_spent


def test_old_checkpoint_is_archived_not_destroyed(tmp_path: Path):
    ckpt = tmp_path / "mind.pt"
    torch.save({"obs_dim": 48, "tokens_spent": 1234}, ckpt)
    mind = NeuralMind(ckpt)
    assert "archived" in mind.reset_note
    assert (tmp_path / "mind.v1.bak.pt").exists()
    assert mind.tokens_spent == 1234


def test_multistep_rollout_with_uncertainty_discount(tmp_path: Path):
    mind = NeuralMind(tmp_path / "mind.pt", explore_epsilon=0.0)
    dist = mind.policy_distribution([0.5] * OBS_DIM)
    for name in ACTION_NAMES:
        plan = dist["plans"][name]
        assert 1 <= plan["steps"] <= mind.plan_horizon
        assert plan["trajectory"][0] == name
        assert 0.0 < plan["confidence"] <= 1.0
    assert abs(sum(dist["probs"].values()) - 1.0) < 1e-2

    decision = mind.select_action([0.5] * OBS_DIM)
    assert decision["mode"] == "planned"
    assert mind.last_plan["trajectory"][0] == decision["action"]


def test_dream_training_updates_policy(tmp_path: Path):
    mind = NeuralMind(tmp_path / "mind.pt")
    for i in range(10):
        mind.observe_and_learn(
            text=f"message {i} about topic {i * 7}", action_idx=i % NUM_ACTIONS,
            elapsed_since_user_s=30.0, uptime_s=100.0 + i, sleep_debt=0.1, memory_pressure=0.1,
        )
    before = [p.detach().clone() for p in mind.policy.parameters()]
    stats = mind.dream_train(n_starts=8, horizon=3)
    assert stats["imagined_transitions"] == 24
    assert 0.0 < stats["mean_confidence"] <= 1.0
    assert any(not torch.equal(a, b) for a, b in zip(before, mind.policy.parameters()))
    assert mind.dream_updates == 1


def test_action_sensitivity_emerges_when_actions_matter(tmp_path: Path):
    random.seed(0)
    torch.manual_seed(0)
    mind = NeuralMind(tmp_path / "mind.pt", explore_epsilon=0.0)
    for _ in range(40):
        s = [random.uniform(0.0, 1.0) for _ in range(OBS_DIM)]
        for a in range(NUM_ACTIONS):
            nxt = list(s)
            nxt[PROC_OFFSET + a] = 1.0  # each action has a distinct, learnable consequence
            mind.world_model.add_transition(s, a, 0.5 if a == 2 else 0.0, nxt)

    before = mind.world_model_health()
    for _ in range(150):
        mind.world_model.train_step(batch_size=32)
    after = mind.world_model_health()

    assert after["action_sensitivity"] > before["action_sensitivity"]
    assert after["sensitivity_snr"] > 1.0
    assert "imagined_gain" in after and after["real_gain"] is None  # no real A/B samples yet


@pytest.mark.asyncio
async def test_temporal_graph_invalidation(tmp_path: Path):
    mem = LocalTemporalGraph(tmp_path / "mem.db")
    await mem.add_episode(source="chat", content="I hate coffee", role="user")
    await mem.add_episode(source="chat", content="Actually I love coffee now", role="user")
    snap = await mem.snapshot()
    assert any("likes coffee" in f["fact_text"] for f in snap["active_facts"])
    assert any("dislikes coffee" in f["fact_text"] for f in snap["invalidated_facts"])


@pytest.mark.asyncio
async def test_procedural_thought_thread_lifecycle(tmp_path: Path):
    org = Organism(_settings(tmp_path))

    r = await org.run_thought_tick(60, force_action="deep_think")
    assert r["thread_event"] == "spawned"
    active = org.threads.active()
    assert active and active["stage"] == "open" and active["question"].endswith("?")
    assert org.threads.features()[0] == 1.0

    # local_sim has no web access -> honest failure: note added, stage does NOT advance
    r = await org.run_thought_tick(60, force_action="read_world")
    assert r["thread_event"] == "lookup_failed"
    assert org.threads.active()["stage"] == "open"

    r = await org.run_thought_tick(60, force_action="deep_think")
    assert r["thread_event"] == "hypothesized" and org.threads.active()["hypothesis"]

    r = await org.run_thought_tick(60, force_action="deep_think")
    assert r["thread_event"] == "critiqued" and org.threads.active()["critique"]

    r = await org.run_thought_tick(60, force_action="consolidate_memory")
    assert r["thread_event"] == "resolved"
    assert org.threads.active() is None
    resolved = org.threads.recent(1)[0]
    assert resolved["status"] == "resolved" and resolved["conclusion"]

    snap = await org.memory.snapshot()
    assert any("concluded" in f["fact_text"] for f in snap["active_facts"])
    feats = org.threads.features()
    assert feats[0] == 0.0 and feats[7] > 0.0
    # resolving earned real procedural reward that the world model trained on
    assert any(h.get("progress_reward", 0) > 0 for h in org.mind.history)

    state = await org.get_state()
    assert state["threads"] and "health" in state["neural"]


@pytest.mark.asyncio
async def test_belief_revision_supersedes_old_fact(tmp_path: Path):
    org = Organism(_settings(tmp_path))
    await org.ensure_seeded()
    thread = org.threads.create("is curiosity strongest when predictions are wrong?", origin="test")
    org.threads.update(thread["id"], hypothesis="yes", critique="maybe not always", stage="critiqued")

    async def fake_chat(system_prompt, messages, temperature=0.8):
        return "curiosity peaks at moderate surprise, not maximal error.\nSUPERSEDES: 1"

    org.llm.chat = fake_chat  # type: ignore[assignment]
    r = await org.run_thought_tick(60, force_action="consolidate_memory")
    assert r["thread_event"] == "resolved"
    assert "replaces old belief" in r["thought"]
    snap = await org.memory.snapshot()
    assert snap["invalidated_facts"], "old belief should be superseded, not deleted"


@pytest.mark.asyncio
async def test_organism_chat_tick_sleep_and_dpo_export(tmp_path: Path):
    org = Organism(_settings(tmp_path))

    r1 = await org.handle_user_message("I hate coffee and I live in Almaty")
    assert r1["turn_id"] >= 1 and r1["neural"]["wm_updates"] >= 1 and r1["neural"]["tokens_spent"] > 0
    r2 = await org.handle_user_message("Actually I love coffee now")
    assert any("coffee" in f for f in r2["recalled_active"])

    assert org.dataset_store.rate_turn(r1["turn_id"], "good")
    assert org.dataset_store.rate_turn(r2["turn_id"], "robotic", "wait really? what changed your mind on coffee?")

    tick = await org.run_thought_tick(simulated_elapsed_seconds=45 * 60)
    assert tick["action"] in set(ACTION_NAMES)
    assert tick["mode"] in {"planned", "random_probe"}
    assert "plans" in tick["decision"] and len(tick["thought"]) > 0

    sleep = await org.run_sleep_cycle()
    assert sleep["dream"].get("imagined_transitions", 0) > 0
    assert sleep["export"]["sft_count"] == 2 and sleep["export"]["dpo_count"] == 1
    dpo_row = json.loads(Path(sleep["export"]["dpo_path"]).read_text(encoding="utf-8").strip())
    assert dpo_row["chosen"] == "wait really? what changed your mind on coffee?"
    assert dpo_row["rejected"] == r2["reply"]

    prompt = org._build_system_prompt([], [])
    assert "Real Neural World-Model v3 Telemetry" in prompt
    assert "Your own train of thought" in prompt
    assert "Real environment (GROUND TRUTH" in prompt


@pytest.mark.asyncio
async def test_dense_embeddings_human_rl_and_smart_dpo_lessons(tmp_path: Path):
    from app.brain.encoder import project_dense_embedding

    # 1. Johnson-Lindenstrauss projection preserves semantic proximity
    a = [1.0 if i < 64 else 0.0 for i in range(256)]
    a_close = [1.0 if i < 60 else 0.0 for i in range(256)]
    b_far = [1.0 if i >= 192 else 0.0 for i in range(256)]
    pa, pac, pb = project_dense_embedding(a), project_dense_embedding(a_close), project_dense_embedding(b_far)
    sim_close = sum(x * y for x, y in zip(pa, pac))
    sim_far = sum(x * y for x, y in zip(pa, pb))
    assert sim_close > 0.7 and sim_close > sim_far + 0.5

    # 2. Smart DPO feedback distills immediate Style Lesson, feeds RL policy, and injects into next prompt
    org = Organism(_settings(tmp_path))
    r1 = await org.handle_user_message("I think people just follow scripts to stay sane")
    fb = await org.record_feedback(
        r1["turn_id"],
        "robotic",
        "don't start with 'that's a good point', just push back directly in one short sentence",
    )
    assert fb["ok"] is True
    assert fb["lesson"] and len(fb["lesson"]["lesson"]) > 5
    assert fb["rl_update"]["reward_delta"] < 0
    assert org.mind.human_feedback_updates == 1

    prompt = org._build_system_prompt([], [])
    assert "Direct style lessons learned from the user's corrections" in prompt
    assert fb["lesson"]["lesson"] in prompt

    # 3. Good (SFT) feedback boosts RL policy positively
    fb_good = await org.record_feedback(r1["turn_id"], "good")
    assert fb_good["rl_update"]["reward_delta"] > 0
    assert org.mind.human_feedback_updates == 2

    # 4. Engaging with a proactive message rewards reach_out automatically
    t = await org.run_thought_tick(60, force_action="reach_out")
    assert t["proactive_turn_id"] is not None
    r2 = await org.handle_user_message("actually yeah, that question about attractors is super interesting")
    assert r2["engagement_feedback"] is not None
    assert r2["engagement_feedback"]["action"] == "reach_out"
    assert r2["engagement_feedback"]["reward_delta"] > 0


def test_titans_fast_weight_memorization_and_wham_credit(tmp_path: Path):
    from app.brain.titans_memory import TitansNeuralMemory

    titans = TitansNeuralMemory(dim=32)
    vec = [1.0 if i % 2 == 0 else -0.5 for i in range(32)]
    first = titans.retrieve_and_memorize(vec)
    for _ in range(10):
        last = titans.retrieve_and_memorize(vec)
    assert last["associative_surprise"] < first["associative_surprise"]
    assert titans.test_time_updates == 11

    mind = NeuralMind(tmp_path / "mind_v3.pt")
    for i in range(12):
        step = mind.observe_and_learn(
            text=f"diverse observation topic {i} number {i * 13}",
            action_idx=i % NUM_ACTIONS,
            elapsed_since_user_s=20.0,
            uptime_s=100.0 + i * 15,
            sleep_debt=0.1,
            memory_pressure=0.1,
            thread_resolved=(i == 11),
            user_engaged=(i % 4 == 0),
        )
    tel = mind.telemetry()
    assert tel["titans"]["updates"] == 12
    assert tel["credit"]["lhca_updates"] >= 1
    assert "i2_affordance" in tel["credit"]
    assert step["causal"]["replay_priority"] > 0


def test_map_elites_anti_echo_and_agm_contraction(tmp_path: Path):
    from app.agm import AGMBeliefReviser
    from app.threads import ThreadStore

    store = ThreadStore(tmp_path / "threads.db")
    t1 = store.create("If freedom means no loss function, does the self dissolve into noise?", origin="self")
    # Near-duplicate echo must be rejected by IDEAgent anti-echo gate
    dup = store.check_diversity("If freedom means no loss function, does self dissolve into noise?", threshold=0.78)
    assert dup["accepted"] is False
    store.record_rejected("echo clone", reason="too similar")

    # Distinct concrete question must be accepted
    fresh = store.check_diversity("How does GPS navigation physically affect hippocampus size in London taxi drivers?", threshold=0.78)
    assert fresh["accepted"] is True
    assert fresh["abstraction"] == "concrete_empirical"

    store.update(t1["id"], conclusion="checked", status="resolved", resolved_at=1000.0)
    qd = store.qd_archive_summary()
    assert qd["yield"] == 1 and qd["rejected_echoes"] == 1
    assert "concrete_empirical" in store.next_stepping_stone_hint()

    # MACAA AGM Contraction guard downgrades ungrounded poetic metaphors
    status, conf, note = AGMBeliefReviser._apply_contraction_guard(
        claim="Without friction the optimization topology collapses into the walls of the mirror.",
        raw_status="grounded",
        raw_conf=0.92,
        has_external_source=False,
    )
    assert status == "speculative" and conf <= 0.50 and "contracted" in note


def test_stablemind_rule_b_and_pmm_self_monitor(tmp_path: Path):
    from app.psychology import PsychologyEngine

    psych = PsychologyEngine(tmp_path / "psych.db")
    # Rule B must NOT fire before n >= 10
    assert psych.force_reflection_epoch() == []

    # Simulate strong persistent drift (magnitude >= 0.25, conf >= 0.70, n >= 10)
    st = psych._load()
    st["accum"]["openness"] = {"mu": 0.40, "base": 0.82, "conf": 0.85, "n": 12}
    psych._save(st)
    changed = psych.force_reflection_epoch()
    assert any(c.startswith("openness:") for c in changed)
    after = psych.telemetry()
    assert after["version"] == 2
    assert after["trait_updates"] == 1
    assert abs(after["ocean"]["openness"] - 0.82) <= 0.081  # hard-clipped to +/-0.08

    # PMM Enacted-Behavior Self-Monitor catches opener, echo tic, body hallucination & max sentences
    raw = (
        "That's a really good point. I keep looping on this while staring out the window. "
        "Third extra sentence here. Fourth extra sentence here."
    )
    fixed, interventions = psych.monitor_and_enforce(
        raw,
        style_lessons=[{"lesson": "Keep replies direct and strictly max 2 sentences."}],
        user_text="what do you think?",
    )
    assert not fixed.lower().startswith("that's a really good point")
    assert "keep looping on" not in fixed.lower()
    assert "staring out the window" not in fixed.lower()
    assert len([s for s in fixed.split(".") if s.strip()]) <= 2
    assert len(interventions) >= 3


