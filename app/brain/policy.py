from __future__ import annotations

import random
from collections import deque
from pathlib import Path
from typing import Any, Deque, Dict, List, Optional, Sequence

import torch
import torch.nn as nn
import torch.nn.functional as F

from app.brain.credit import WHAMCreditEngine
from app.brain.encoder import (
    ACTION_NAMES,
    NUM_ACTIONS,
    OBS_DIM,
    P_HAS_ACTIVE,
    P_PROGRESS,
    P_RESOLVED_RECENT,
    SEMANTIC_DIM,
    V_BUDGET,
    V_MEM_PRESSURE,
    V_SILENCE,
    V_SLEEP_DEBT,
    SensoryEncoder,
)
from app.brain.titans_memory import TitansNeuralMemory
from app.brain.world_model import EnsembleWorldModel

ARCH_VERSION = 3
PLAN_HORIZON = 3          # imagined steps per candidate action
PLAN_GAMMA = 0.9          # discount for later imagined steps
UNCERTAINTY_KAPPA = 120.0  # how fast confidence decays with ensemble disagreement
UNCERTAINTY_CUTOFF = 0.03  # stop trusting a rollout once members disagree this much (report §9.3 / §9.7)
EXPENSIVE_ACTIONS = {"read_world", "deep_think", "reach_out", "consolidate_memory"}


class ActorCriticNet(nn.Module):
    """Online Advantage Actor-Critic (A2C) policy over the 6 organism actions."""

    def __init__(self, obs_dim: int = OBS_DIM, num_actions: int = NUM_ACTIONS, hidden_dim: int = 96):
        super().__init__()
        self.backbone = nn.Sequential(
            nn.Linear(obs_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.SiLU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.SiLU(),
        )
        self.actor = nn.Linear(hidden_dim, num_actions)
        self.critic = nn.Linear(hidden_dim, 1)

    def forward(self, obs: torch.Tensor):
        h = self.backbone(obs)
        return self.actor(h), self.critic(h).squeeze(-1)


def _mean(xs: Sequence[float]) -> float:
    return sum(xs) / len(xs) if xs else 0.0


class NeuralMind:
    """Agentic World-Model Mind.

    - Ensemble World Model: real surprise + epistemic uncertainty, learned online every turn
    - Multi-step Active Inference planning: imagined H-step rollouts per action, discounted by
      ensemble disagreement and truncated when the model stops being trustworthy
    - Online A2C policy trained on real reward, plus Dreamer-style training inside imagined rollouts
    - Health metrics: action sensitivity (SNR) and functional gain (planned vs random, real + imagined)
    """

    def __init__(
        self,
        checkpoint_path: Path,
        token_budget: int = 120_000,
        explore_epsilon: float = 0.12,
        plan_horizon: int = PLAN_HORIZON,
    ):
        self.checkpoint_path = checkpoint_path
        self.checkpoint_path.parent.mkdir(parents=True, exist_ok=True)
        self.token_budget = max(1000, int(token_budget))
        self.explore_epsilon = float(explore_epsilon)
        self.plan_horizon = max(1, int(plan_horizon))
        self.tokens_spent: int = 0

        self.encoder = SensoryEncoder()
        self.world_model = EnsembleWorldModel(obs_dim=OBS_DIM, num_actions=NUM_ACTIONS)
        self.policy = ActorCriticNet(obs_dim=OBS_DIM, num_actions=NUM_ACTIONS)
        self.policy_optimizer = torch.optim.Adam(self.policy.parameters(), lr=2e-3)
        self.titans = TitansNeuralMemory(dim=SEMANTIC_DIM)
        self.credit = WHAMCreditEngine(obs_dim=OBS_DIM, num_actions=NUM_ACTIONS)

        self.recent_semantic_vecs: Deque[List[float]] = deque(maxlen=12)
        self.last_obs: Optional[List[float]] = None
        self.last_action: int = 0
        self.surprise_ema: float = 0.08
        self.epistemic_ema: float = 0.02
        self.last_surprise: float = 0.0
        self.last_epistemic: float = 0.0
        self.last_reward: float = 0.0
        self.last_policy_loss: float = 0.0
        self.policy_updates: int = 0
        self.dream_updates: int = 0
        self.human_feedback_updates: int = 0
        self.human_reward_ema: float = 0.0
        self.embedding_mode: str = "hash"
        self.last_dream: Dict[str, float] = {}
        self.last_plan: Dict[str, Any] = {}
        self.reward_by_mode: Dict[str, Deque[float]] = {
            "planned": deque(maxlen=60),
            "random_probe": deque(maxlen=60),
        }
        self.history: Deque[Dict[str, Any]] = deque(maxlen=40)
        self.reset_note: str = ""

        self._load()

    # ------------------------------------------------------------------ budget
    @property
    def budget_remaining(self) -> float:
        return max(0.0, 1.0 - (self.tokens_spent / float(self.token_budget)))

    def record_token_spend(self, approx_tokens: int) -> None:
        self.tokens_spent += max(0, int(approx_tokens))

    # ------------------------------------------------------------------ planning
    def _pragmatic_risk(self, p: Sequence[float], c: Sequence[float], action_idx: int) -> float:
        """Expected homeostatic + procedural risk of landing in predicted state p from current state c."""
        name = ACTION_NAMES[action_idx]
        budget_risk = max(0.0, 0.25 - p[V_BUDGET]) * 3.0
        sleep_risk = max(0.0, p[V_SLEEP_DEBT] - 0.60) * 2.0
        mem_risk = max(0.0, p[V_MEM_PRESSURE] - 0.55) * 1.5
        silence_risk = max(0.0, p[V_SILENCE] - 0.65) * 1.1

        # Exact, known resource rules of her environment (priors while the world model is young)
        if name == "sleep_replay":
            sleep_risk *= 0.2
            mem_risk *= 0.2
        elif name == "consolidate_memory":
            mem_risk *= 0.3
        elif name == "reach_out":
            silence_risk *= 0.25
        elif name == "listen_wait":
            budget_risk *= 0.3
        if name in EXPENSIVE_ACTIONS and self.budget_remaining < 0.15:
            budget_risk += 1.2

        # Agentic/procedural preferences (report §6.6): have an open question, advance it, resolve it
        procedural = (
            0.3 * max(0.0, 1.0 - p[P_HAS_ACTIVE])
            - 0.6 * max(0.0, p[P_PROGRESS] - c[P_PROGRESS])
            - 1.2 * max(0.0, p[P_RESOLVED_RECENT] - c[P_RESOLVED_RECENT])
        )
        return float(budget_risk + sleep_risk + mem_risk + silence_risk + procedural)

    def _step_score(
        self,
        p: Sequence[float],
        c: Sequence[float],
        action_idx: int,
        epistemic: float,
        reward: float,
        beta: float,
        epi_scale: float,
    ) -> float:
        """One-step Expected Free Energy: risk - beta * curiosity - learned reward (lower is better)."""
        curiosity = min(5.0, epistemic / epi_scale)
        return self._pragmatic_risk(p, c, action_idx) - beta * curiosity - 0.5 * reward

    @torch.no_grad()
    def _rollout(self, obs: torch.Tensor, first_action: int, beta: float, epi_scale: float) -> Dict[str, Any]:
        """Imagine an H-step future starting with `first_action`, then greedy EFE actions.

        Each step's contribution is weighted by accumulated confidence 1/(1+kappa*epi); the rollout
        is truncated when ensemble disagreement exceeds the cutoff (don't plan on hallucinations).
        """
        o = obs
        total = 0.0
        confidence = 1.0
        trajectory: List[str] = []
        truncated = False
        a = first_action
        for t in range(self.plan_horizon):
            means, epis, rews = self.world_model.predict_all_actions(o)
            c = o.tolist()
            preds = means.tolist()
            el = epis.tolist()
            rl = rews.tolist()
            scores = [self._step_score(preds[i], c, i, el[i], rl[i], beta, epi_scale) for i in range(NUM_ACTIONS)]
            if t > 0:
                a = min(range(NUM_ACTIONS), key=lambda i: scores[i])
            total += (PLAN_GAMMA ** t) * confidence * scores[a]
            trajectory.append(ACTION_NAMES[a])
            confidence *= 1.0 / (1.0 + UNCERTAINTY_KAPPA * el[a])
            if el[a] > UNCERTAINTY_CUTOFF:
                truncated = True
                break
            o = means[a].clamp(-1.0, 1.0)
        return {
            "G": round(total, 5),
            "confidence": round(confidence, 4),
            "trajectory": trajectory,
            "steps": len(trajectory),
            "truncated": truncated,
        }

    @torch.no_grad()
    def policy_distribution(self, obs: Sequence[float], temperature: float = 0.85) -> Dict[str, Any]:
        """Blend multi-step Active Inference (-EFE over imagined futures) with the learned actor."""
        o = torch.tensor(list(obs), dtype=torch.float32)
        beta = 0.15 * self.budget_remaining  # bolder curiosity when real budget is healthy
        epi_scale = max(self.epistemic_ema, 1e-4)

        plans = {name: self._rollout(o, i, beta, epi_scale) for i, name in enumerate(ACTION_NAMES)}
        efe = {name: plans[name]["G"] for name in ACTION_NAMES}
        _, first_epis, _ = self.world_model.predict_all_actions(o)

        logits, value = self.policy(o.unsqueeze(0))
        logits = logits.squeeze(0)
        neg_efe = torch.tensor([-efe[name] for name in ACTION_NAMES], dtype=torch.float32)
        if neg_efe.std() > 1e-6:
            neg_efe = (neg_efe - neg_efe.mean()) / (neg_efe.std() + 1e-6)

        actor_weight = min(0.65, 0.15 + 0.01 * self.policy_updates + 0.02 * self.dream_updates)
        combined = actor_weight * logits + (1.0 - actor_weight) * neg_efe
        probs = F.softmax(combined / max(0.1, temperature), dim=-1)

        return {
            "probs": {name: round(float(probs[i].item()), 4) for i, name in enumerate(ACTION_NAMES)},
            "efe": efe,
            "plans": plans,
            "epistemic": {name: round(float(first_epis[i].item()), 6) for i, name in enumerate(ACTION_NAMES)},
            "state_value": round(float(value.item()), 5),
            "actor_weight": round(actor_weight, 3),
        }

    def select_action(self, obs: Sequence[float], temperature: float = 0.85, allow_explore: bool = True) -> Dict[str, Any]:
        dist = self.policy_distribution(obs, temperature)
        if allow_explore and random.random() < self.explore_epsilon:
            # Random probe: keeps exploring AND provides the control group for the functional-gain A/B test
            idx = random.randrange(NUM_ACTIONS)
            mode = "random_probe"
        else:
            p = torch.tensor([dist["probs"][n] for n in ACTION_NAMES], dtype=torch.float32)
            idx = int(torch.multinomial(p, num_samples=1).item())
            mode = "planned"
        name = ACTION_NAMES[idx]
        self.last_plan = {"action": name, "mode": mode, **dist["plans"][name]}
        return {"action_idx": idx, "action": name, "mode": mode, **dist}

    # ------------------------------------------------------------------ learning
    def observe_and_learn(
        self,
        *,
        text: str,
        action_idx: int,
        elapsed_since_user_s: float,
        uptime_s: float,
        sleep_debt: float,
        memory_pressure: float,
        token_cost: int = 0,
        is_user_event: bool = False,
        procedural: Optional[Sequence[float]] = None,
        obs_before: Optional[List[float]] = None,
        decision_mode: str = "planned",
        semantic_embedding: Optional[Sequence[float]] = None,
        human_reward_bonus: float = 0.0,
        thread_resolved: bool = False,
        user_engaged: bool = False,
    ) -> Dict[str, Any]:
        """Encode observation, update Titans test-time memory, probe WHAM causal ladder, and update WM + Policy."""
        self.record_token_spend(token_cost)
        self.embedding_mode = "dense" if (semantic_embedding is not None and len(semantic_embedding) > 0) else "hash"
        obs_next, sem_vec, novelty = self.encoder.encode(
            text,
            elapsed_since_user_s=elapsed_since_user_s,
            uptime_s=uptime_s,
            budget_remaining=self.budget_remaining,
            sleep_debt=sleep_debt,
            surprise_ema=self.surprise_ema,
            epistemic_ema=self.epistemic_ema,
            memory_pressure=memory_pressure,
            recent_semantic_vecs=self.recent_semantic_vecs,
            is_user_event=is_user_event,
            procedural=procedural,
            semantic_embedding=semantic_embedding,
        )
        self.recent_semantic_vecs.append(sem_vec)

        # Titans test-time neural memory update (live surprise-gradient + momentum + adaptive decay)
        titans_step = self.titans.retrieve_and_memorize(sem_vec)

        obs_t = obs_before if obs_before is not None else self.last_obs
        surprise = 0.0
        epistemic = 0.0
        wm_loss = self.world_model.last_loss
        reward = 0.0
        progress_reward = 0.0
        causal_probe: Dict[str, float] = {"i1_surprise": 0.0, "i2_affordance": 0.0, "i3_counterfactual": 0.0, "replay_priority": 0.1}
        credit_info: Dict[str, Any] = {}

        if obs_t is not None:
            prev_surprise = self.surprise_ema
            surprise, epistemic = self.world_model.compute_surprise(obs_t, action_idx, obs_next)

            learning_progress = max(-0.5, min(0.5, (prev_surprise - surprise) * 4.0))
            cost_penalty = (token_cost / float(self.token_budget)) * 8.0
            homeo_penalty = max(0.0, sleep_debt - 0.7) * 0.4 + max(0.0, 0.15 - self.budget_remaining) * 0.8
            progress_reward = (
                0.3 * max(0.0, obs_next[P_PROGRESS] - obs_t[P_PROGRESS])
                + 1.2 * max(0.0, obs_next[P_RESOLVED_RECENT] - obs_t[P_RESOLVED_RECENT])
                + 0.1 * max(0.0, obs_next[P_HAS_ACTIVE] - obs_t[P_HAS_ACTIVE])
            )
            reward = round(
                0.45 * learning_progress
                + 0.35 * novelty
                + progress_reward
                + float(human_reward_bonus)
                - cost_penalty
                - homeo_penalty,
                5,
            )

            # WHAM causal ladder probe (I_1 Seeing, I_2 Doing/Affordance, I_3 Counterfactual)
            with torch.no_grad():
                o_t_tensor = torch.tensor([obs_t], dtype=torch.float32)
                o_next_tensor = torch.tensor([obs_next], dtype=torch.float32)
                logits_t, v_t_val = self.policy(o_t_tensor)
                _, v_next_val = self.policy(o_next_tensor)
                pi_probs = F.softmax(logits_t[0], dim=-1).tolist()
                v_t_f = float(self.credit.fused_value(o_t_tensor, v_t_val)[0].item())
                v_next_f = float(self.credit.fused_value(o_next_tensor, v_next_val)[0].item())
                td_adv = reward + 0.92 * v_next_f - v_t_f
                value_drop = v_next_f - v_t_f

            causal_probe = self.credit.probe_causal_ladder(
                world_model=self.world_model,
                critic_fn=lambda x: self.policy(x)[1],
                obs_t=obs_t,
                policy_probs=pi_probs,
                chosen_action=action_idx,
                surprise_i1=surprise,
            )

            credit_info = self.credit.record_step_and_assign_credit(
                obs_t=obs_t,
                action_idx=action_idx,
                policy_probs=pi_probs,
                step_reward=reward,
                td_advantage=td_adv,
                value_drop=value_drop,
                surprise_i1=surprise,
                surprise_ema=self.surprise_ema,
                affordance_i2=causal_probe["i2_affordance"],
                thread_resolved=thread_resolved,
                user_engaged=user_engaged,
            )

            self.world_model.add_transition(
                obs_t, action_idx, reward, obs_next, priority=causal_probe["replay_priority"]
            )
            wm_loss = self.world_model.train_step(batch_size=16, steps=2)
            self._update_actor_critic(
                obs_t,
                action_idx,
                reward,
                obs_next,
                shaped_advantage=credit_info.get("shaped_advantage"),
            )

            self.surprise_ema = 0.8 * self.surprise_ema + 0.2 * surprise
            self.epistemic_ema = 0.8 * self.epistemic_ema + 0.2 * epistemic
            self.last_surprise = surprise
            self.last_epistemic = epistemic
            self.last_reward = reward
            if decision_mode in self.reward_by_mode:
                self.reward_by_mode[decision_mode].append(reward)

            self.history.append(
                {
                    "surprise": round(surprise, 5),
                    "epistemic": round(epistemic, 6),
                    "reward": reward,
                    "wm_loss": round(wm_loss, 5),
                    "novelty": round(novelty, 4),
                    "progress_reward": round(progress_reward, 4),
                    "i2_affordance": causal_probe["i2_affordance"],
                    "titans_surprise": titans_step["associative_surprise"],
                    "action": ACTION_NAMES[action_idx],
                    "mode": decision_mode,
                }
            )

        self.last_obs = obs_next
        self.last_action = action_idx
        self._save()

        return {
            "obs": obs_next,
            "surprise": round(surprise, 5),
            "epistemic": round(epistemic, 6),
            "novelty": round(novelty, 4),
            "reward": reward,
            "progress_reward": round(progress_reward, 4),
            "wm_loss": round(wm_loss, 5),
            "titans": titans_step,
            "causal": causal_probe,
            "credit": credit_info,
        }

    def _update_actor_critic(
        self,
        obs_t: List[float],
        action_idx: int,
        reward: float,
        obs_next: List[float],
        shaped_advantage: Optional[float] = None,
    ) -> None:
        o_t = torch.tensor(obs_t, dtype=torch.float32).unsqueeze(0)
        o_next = torch.tensor(obs_next, dtype=torch.float32).unsqueeze(0)

        logits, v_t = self.policy(o_t)
        with torch.no_grad():
            _, v_next = self.policy(o_next)
            v_next_fused = self.credit.fused_value(o_next, v_next)
            td_target = torch.tensor([reward], dtype=torch.float32) + 0.92 * v_next_fused

        advantage = (
            torch.tensor([float(shaped_advantage)], dtype=torch.float32)
            if shaped_advantage is not None
            else (td_target - v_t)
        )
        log_probs = F.log_softmax(logits, dim=-1)
        probs = F.softmax(logits, dim=-1)
        entropy = -(probs * log_probs).sum(dim=-1).mean()

        actor_loss = -(log_probs[0, action_idx] * advantage.detach()).mean()
        critic_loss = F.mse_loss(v_t, td_target.detach())
        loss = actor_loss + 0.5 * critic_loss - 0.02 * entropy

        self.policy_optimizer.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(self.policy.parameters(), max_norm=2.0)
        self.policy_optimizer.step()
        self.policy_updates += 1
        self.last_policy_loss = float(loss.item())

    def apply_human_feedback(
        self,
        reward_delta: float,
        *,
        action_idx: Optional[int] = None,
        obs_t: Optional[List[float]] = None,
        label: str = "feedback",
    ) -> Dict[str, Any]:
        """Feed real human engagement (Good SFT, Robotic DPO, or proactive reply engagement) directly into RL."""
        o_t = obs_t if (obs_t is not None and len(obs_t) == OBS_DIM) else self.last_obs
        o_next = self.last_obs if (self.last_obs is not None and len(self.last_obs) == OBS_DIM) else o_t
        act = int(action_idx) if action_idx is not None else self.last_action
        r = max(-1.0, min(1.0, float(reward_delta)))

        if o_t is not None and o_next is not None:
            self.world_model.add_transition(o_t, act, r, o_next, priority=1.5)
            self.world_model.train_step(batch_size=16, steps=1)
            self._update_actor_critic(o_t, act, r, o_next)
            if r < 0:
                self.credit.register_focal_dpo_repair(o_t, act)

        self.human_feedback_updates += 1
        self.human_reward_ema = round(0.75 * self.human_reward_ema + 0.25 * r, 5)
        self.last_reward = round(r, 5)
        self.history.append(
            {
                "surprise": round(self.last_surprise, 5),
                "epistemic": round(self.last_epistemic, 6),
                "reward": round(r, 5),
                "wm_loss": round(self.world_model.last_loss, 5),
                "novelty": 0.0,
                "progress_reward": 0.0,
                "action": ACTION_NAMES[act],
                "mode": f"human_{label}",
            }
        )
        self._save()
        return {
            "reward_delta": round(r, 4),
            "action": ACTION_NAMES[act],
            "human_feedback_updates": self.human_feedback_updates,
            "human_reward_ema": self.human_reward_ema,
        }

    def sleep_replay_train(self, epochs: int = 8) -> float:
        loss = self.world_model.train_step(batch_size=32, steps=epochs)
        self._save()
        return loss

    def dream_train(self, n_starts: int = 24, horizon: int = 4) -> Dict[str, Any]:
        """Dreamer-style imagination training: the actor-critic learns inside the world model's own
        imagined futures (start states = real lived states), weighted by model confidence."""
        pool = list(self.world_model.replay)
        if len(pool) < 2:
            return {"imagined_transitions": 0}

        # WHAM prioritized dream starts: sample around causal bottleneck states, not boring routine steps
        starts = [t.next_obs for t in self.world_model.sample_prioritized(n_starts)]
        obs = torch.tensor(starts, dtype=torch.float32)
        loss_total = torch.tensor(0.0)
        imagined_rewards: List[float] = []
        confidences: List[float] = []

        for _ in range(horizon):
            logits, v = self.policy(obs)
            dist = torch.distributions.Categorical(logits=logits)
            actions = dist.sample()
            with torch.no_grad():
                mean, epi, r_hat = self.world_model.predict_batch(obs, actions)
                conf = 1.0 / (1.0 + UNCERTAINTY_KAPPA * epi)
                nxt = mean.clamp(-1.0, 1.0)
                _, v_next = self.policy(nxt)
                target = r_hat + 0.92 * v_next
            advantage = target - v
            actor_loss = -(dist.log_prob(actions) * advantage.detach() * conf).mean()
            critic_loss = (conf * (v - target) ** 2).mean()
            loss_total = loss_total + actor_loss + 0.5 * critic_loss - 0.01 * dist.entropy().mean()
            imagined_rewards.extend(r_hat.tolist())
            confidences.extend(conf.tolist())
            obs = nxt

        self.policy_optimizer.zero_grad()
        (loss_total / horizon).backward()
        torch.nn.utils.clip_grad_norm_(self.policy.parameters(), max_norm=2.0)
        self.policy_optimizer.step()
        self.dream_updates += 1

        self.last_dream = {
            "imagined_transitions": n_starts * horizon,
            "mean_imagined_reward": round(_mean(imagined_rewards), 5),
            "mean_confidence": round(_mean(confidences), 4),
            "loss": round(float(loss_total.item()) / horizon, 5),
        }
        self._save()
        return dict(self.last_dream)

    # ------------------------------------------------------------------ evaluation
    @torch.no_grad()
    def world_model_health(self, n_states: int = 12, n_functional: int = 6) -> Dict[str, Any]:
        """Functional checks instead of vibes (report §5.5, §8):

        - action_sensitivity: how differently the model predicts the future across the 6 actions
        - sensitivity_snr:     action effect size vs ensemble disagreement (>1 = actions are distinguishable)
        - imagined_gain:       planner vs random over imagined rollouts (model-estimated reward)
        - real_gain:           planned vs random-probe ticks on REAL rewards (in-the-loop A/B)
        """
        replay = list(self.world_model.replay)
        states = [t.next_obs for t in replay[-n_states:]]
        if not states:
            states = [self.last_obs] if self.last_obs is not None else [[0.0] * OBS_DIM]

        beta = 0.15 * self.budget_remaining
        epi_scale = max(self.epistemic_ema, 1e-4)

        action_vars: List[float] = []
        ensemble_vars: List[float] = []
        for s in states:
            means, epis, _ = self.world_model.predict_all_actions(torch.tensor(s, dtype=torch.float32))
            action_vars.append(float(means.var(dim=0, unbiased=False).mean().item()))
            ensemble_vars.append(float(epis.mean().item()))
        sensitivity = _mean(action_vars)
        ensemble = _mean(ensemble_vars)

        rng = random.Random(1234)
        planner_returns: List[float] = []
        random_returns: List[float] = []
        for s in states[-n_functional:]:
            for mode in ("planner", "random"):
                o = torch.tensor(s, dtype=torch.float32)
                ret, conf = 0.0, 1.0
                for t in range(self.plan_horizon):
                    means, epis, rews = self.world_model.predict_all_actions(o)
                    if mode == "planner":
                        c, preds, el, rl = o.tolist(), means.tolist(), epis.tolist(), rews.tolist()
                        a = min(
                            range(NUM_ACTIONS),
                            key=lambda i: self._step_score(preds[i], c, i, el[i], rl[i], beta, epi_scale),
                        )
                    else:
                        a = rng.randrange(NUM_ACTIONS)
                    ret += (PLAN_GAMMA ** t) * conf * float(rews[a].item())
                    conf *= 1.0 / (1.0 + UNCERTAINTY_KAPPA * float(epis[a].item()))
                    o = means[a].clamp(-1.0, 1.0)
                (planner_returns if mode == "planner" else random_returns).append(ret)

        planned = list(self.reward_by_mode["planned"])
        probes = list(self.reward_by_mode["random_probe"])
        real_gain = round(_mean(planned) - _mean(probes), 5) if len(planned) >= 3 and len(probes) >= 3 else None

        return {
            "action_sensitivity": round(sensitivity, 7),
            "ensemble_disagreement": round(ensemble, 7),
            "sensitivity_snr": round(sensitivity / (ensemble + 1e-8), 3),
            "imagined_gain": round(_mean(planner_returns) - _mean(random_returns), 5),
            "real_gain": real_gain,
            "real_samples": {"planned": len(planned), "random_probe": len(probes)},
            "reward_model_loss": round(self.world_model.last_reward_loss, 5),
        }

    def cognitive_state_label(self) -> str:
        if self.budget_remaining < 0.15:
            return "conserving compute"
        if self.last_surprise > max(0.18, self.surprise_ema * 1.4):
            return "surprised / updating model"
        if self.epistemic_ema > 0.03:
            return "high epistemic curiosity"
        if self.last_surprise < 0.04 and self.world_model.total_updates > 5:
            return "habituated / seeking novelty"
        return "observing / steady"

    def telemetry(self) -> Dict[str, Any]:
        dist = self.policy_distribution(self.last_obs if self.last_obs is not None else [0.0] * OBS_DIM)
        return {
            "state_label": self.cognitive_state_label(),
            "surprise": round(self.last_surprise, 5),
            "surprise_ema": round(self.surprise_ema, 5),
            "epistemic": round(self.last_epistemic, 6),
            "epistemic_ema": round(self.epistemic_ema, 6),
            "last_reward": round(self.last_reward, 5),
            "wm_loss": round(self.world_model.last_loss, 5),
            "wm_updates": self.world_model.total_updates,
            "policy_updates": self.policy_updates,
            "dream_updates": self.dream_updates,
            "human_feedback_updates": self.human_feedback_updates,
            "human_reward_ema": round(self.human_reward_ema, 4),
            "embedding_mode": self.embedding_mode,
            "last_dream": self.last_dream,
            "replay_size": len(self.world_model.replay),
            "tokens_spent": self.tokens_spent,
            "token_budget": self.token_budget,
            "budget_remaining": round(self.budget_remaining, 4),
            "plan_horizon": self.plan_horizon,
            "action_probs": dist["probs"],
            "efe": dist["efe"],
            "plans": dist["plans"],
            "actor_weight": dist["actor_weight"],
            "state_value": dist["state_value"],
            "last_plan": self.last_plan,
            "health": self.world_model_health(),
            "titans": self.titans.telemetry(),
            "credit": self.credit.telemetry(),
            "reset_note": self.reset_note,
            "history": list(self.history)[-20:],
        }

    # ------------------------------------------------------------------ persistence
    def _save(self) -> None:
        torch.save(
            {
                "arch_version": ARCH_VERSION,
                "obs_dim": OBS_DIM,
                "world_model": self.world_model.state_dict(),
                "policy": self.policy.state_dict(),
                "titans": self.titans.state_dict(),
                "credit": self.credit.state_dict(),
                "tokens_spent": self.tokens_spent,
                "surprise_ema": self.surprise_ema,
                "epistemic_ema": self.epistemic_ema,
                "last_surprise": self.last_surprise,
                "last_epistemic": self.last_epistemic,
                "last_reward": self.last_reward,
                "wm_updates": self.world_model.total_updates,
                "wm_loss": self.world_model.last_loss,
                "policy_updates": self.policy_updates,
                "dream_updates": self.dream_updates,
                "human_feedback_updates": self.human_feedback_updates,
                "human_reward_ema": self.human_reward_ema,
                "embedding_mode": self.embedding_mode,
                "last_dream": self.last_dream,
                "last_plan": self.last_plan,
                "reward_by_mode": {k: list(v) for k, v in self.reward_by_mode.items()},
                "last_obs": self.last_obs,
                "last_action": self.last_action,
                "replay": [
                    (t.obs, t.action, t.reward, t.next_obs) for t in list(self.world_model.replay)[-200:]
                ],
                "history": list(self.history),
            },
            self.checkpoint_path,
        )

    def _load(self) -> None:
        if not self.checkpoint_path.exists():
            return
        try:
            ckpt = torch.load(self.checkpoint_path, map_location="cpu", weights_only=False)
        except Exception as exc:
            self.reset_note = f"could not read checkpoint ({exc}); starting fresh"
            return

        if ckpt.get("obs_dim") != OBS_DIM:
            old_version = ckpt.get("arch_version", 1)
            archive = self.checkpoint_path.with_name(f"{self.checkpoint_path.stem}.v{old_version}.bak.pt")
            self.checkpoint_path.rename(archive)
            self.tokens_spent = int(ckpt.get("tokens_spent", 0))  # real spend carries over
            self.reset_note = f"upgraded brain architecture v{old_version} -> v{ARCH_VERSION}; old weights archived to {archive.name}"
            return

        try:
            self.world_model.load_state_dict(ckpt["world_model"])
            self.policy.load_state_dict(ckpt["policy"])
            if "titans" in ckpt:
                self.titans.load_state_dict(ckpt["titans"])
            if "credit" in ckpt:
                self.credit.load_state_dict(ckpt["credit"])
            self.tokens_spent = int(ckpt.get("tokens_spent", 0))
            self.surprise_ema = float(ckpt.get("surprise_ema", 0.08))
            self.epistemic_ema = float(ckpt.get("epistemic_ema", 0.02))
            self.last_surprise = float(ckpt.get("last_surprise", 0.0))
            self.last_epistemic = float(ckpt.get("last_epistemic", 0.0))
            self.last_reward = float(ckpt.get("last_reward", 0.0))
            self.world_model.total_updates = int(ckpt.get("wm_updates", 0))
            self.world_model.last_loss = float(ckpt.get("wm_loss", 0.0))
            self.policy_updates = int(ckpt.get("policy_updates", 0))
            self.dream_updates = int(ckpt.get("dream_updates", 0))
            self.human_feedback_updates = int(ckpt.get("human_feedback_updates", 0))
            self.human_reward_ema = float(ckpt.get("human_reward_ema", 0.0))
            self.embedding_mode = str(ckpt.get("embedding_mode", "hash"))
            self.last_dream = dict(ckpt.get("last_dream", {}))
            self.last_plan = dict(ckpt.get("last_plan", {}))
            for mode, values in ckpt.get("reward_by_mode", {}).items():
                if mode in self.reward_by_mode:
                    self.reward_by_mode[mode].extend(values)
            self.last_obs = ckpt.get("last_obs")
            self.last_action = int(ckpt.get("last_action", 0))
            for obs_t, act, rew, next_obs in ckpt.get("replay", []):
                self.world_model.add_transition(obs_t, int(act), float(rew), next_obs)
            for item in ckpt.get("history", []):
                self.history.append(item)
        except Exception as exc:
            self.reset_note = f"checkpoint incompatible ({exc}); starting fresh"
