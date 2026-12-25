"""Long-Horizon Causal Credit Assignment Engine.

Synthesizes 5 credit-assignment research papers into one cohesive module:
1. WHAM (NeurIPS 2026): Pearl's 3 causal rungs inside the world model:
   - I_1 (Seeing): prediction surprise
   - I_2 (Doing / Causal Affordance): KL divergence of action-intervened return distributions do(A=a)
   - I_3 (Imagining): counterfactual partial state perturbation sensitivity
   + Bottleneck state detection & Hierarchical Bottleneck Critic V_chi jumping across gaps Delta_i.
2. LHCA (2026): Learned Hindsight Credit estimator P(a_t | s_t, future_outcome) / pi(a_t | s_t).
3. GACA (2026): Granularity-adaptive mixing lambda_t between episode/thread credit and step credit.
4. FocalRL (ICLR 2027): Focal value-drop detection (Delta V < threshold) for local action repair.
5. Agentic CA Diagnostics (2026): Heterogeneous per-action-class credit channels.
"""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass
from typing import Any, Callable, Deque, Dict, List, Optional, Sequence, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

from app.brain.encoder import ACTION_NAMES, NUM_ACTIONS, OBS_DIM, PROC_OFFSET, PROCEDURAL_DIM

ACTION_CLASS_MAP = {
    "listen_wait": "rest",
    "read_world": "external_search",
    "consolidate_memory": "memory_write",
    "reach_out": "speech",
    "deep_think": "internal_thought",
    "sleep_replay": "consolidation",
}


@dataclass
class BottleneckNode:
    step_idx: int
    obs: List[float]
    action: int
    affordance_i2: float
    cum_reward_since_prev: float


class BottleneckCriticNet(nn.Module):
    """WHAM Hierarchical Bottleneck Critic V_chi: jumps directly across sparse bottleneck chains."""

    def __init__(self, obs_dim: int = OBS_DIM, hidden_dim: int = 64):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(obs_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.SiLU(),
            nn.Linear(hidden_dim, 1),
        )

    def forward(self, obs: torch.Tensor) -> torch.Tensor:
        return self.net(obs).squeeze(-1)


class HindsightEstimatorNet(nn.Module):
    """LHCA lightweight hindsight conditional pi_phi(a_t | s_t, f(tau_{>t})).

    Future summary f(tau_{>t}) is a 3-dim vector: [realized_return, thread_resolved, user_engaged].
    """

    def __init__(self, obs_dim: int = OBS_DIM, future_dim: int = 3, num_actions: int = NUM_ACTIONS):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(obs_dim + future_dim, 64),
            nn.SiLU(),
            nn.Linear(64, num_actions),
        )

    def forward(self, obs: torch.Tensor, future_feat: torch.Tensor) -> torch.Tensor:
        return self.net(torch.cat([obs, future_feat], dim=-1))


class WHAMCreditEngine:
    def __init__(self, obs_dim: int = OBS_DIM, num_actions: int = NUM_ACTIONS, gamma: float = 0.92):
        self.obs_dim = obs_dim
        self.num_actions = num_actions
        self.gamma = gamma

        self.bn_critic = BottleneckCriticNet(obs_dim=obs_dim)
        self.bn_opt = torch.optim.Adam(self.bn_critic.parameters(), lr=2.5e-3)

        self.hindsight = HindsightEstimatorNet(obs_dim=obs_dim, num_actions=num_actions)
        self.hindsight_opt = torch.optim.Adam(self.hindsight.parameters(), lr=3e-3)

        self.step_counter: int = 0
        self.affordance_ema: float = 0.01
        self.last_i1: float = 0.0
        self.last_i2: float = 0.0
        self.last_i3: float = 0.0
        self.last_priority: float = 0.1
        self.last_rho: float = 1.0
        self.last_gaca_lambda: float = 0.5

        self.bottlenecks: Deque[BottleneckNode] = deque(maxlen=64)
        self.accum_reward_since_bn: float = 0.0
        self.steps_since_bn: int = 0
        self.bn_updates: int = 0
        self.hindsight_updates: int = 0

        # Pending trajectory window for LHCA hindsight updates once future outcome realizes
        self.pending_steps: Deque[Dict[str, Any]] = deque(maxlen=16)
        # FocalRL diagnosed value-drop states
        self.focal_repairs: Deque[Dict[str, Any]] = deque(maxlen=32)
        # Per-action-class credit ledger (CA Survey diagnostic)
        self.class_credit: Dict[str, List[float]] = {c: [] for c in set(ACTION_CLASS_MAP.values())}

    @torch.no_grad()
    def probe_causal_ladder(
        self,
        world_model: Any,
        critic_fn: Callable[[torch.Tensor], torch.Tensor],
        obs_t: Sequence[float],
        policy_probs: Sequence[float],
        chosen_action: int,
        surprise_i1: float,
    ) -> Dict[str, float]:
        """Compute WHAM's 3 causal signals (I_1 Seeing, I_2 Doing/Affordance, I_3 Counterfactual)."""
        o = torch.tensor(list(obs_t), dtype=torch.float32)
        means, _, rews = world_model.predict_all_actions(o)
        next_vals = critic_fn(means)
        q_vals = rews + self.gamma * next_vals  # (A,)

        # Level 2 (Doing): KL spread of interventional return softmax vs policy-weighted mixture
        pi = torch.tensor(list(policy_probs), dtype=torch.float32).clamp(min=1e-5)
        pi = pi / pi.sum()
        # Temperature-scaled return distribution across interventions do(A=a)
        q_centered = (q_vals - q_vals.mean()) / 0.25
        p_intervene = F.softmax(q_centered, dim=-1).clamp(min=1e-6)
        i2_kl = float(torch.sum(p_intervene * torch.log(p_intervene / pi)).item())
        q_spread = float(q_vals.std(unbiased=False).item())
        i2 = max(0.0, 0.5 * i2_kl + q_spread)

        # Level 3 (Imagining / Partial Abduction): redraw procedural patch & compare predicted value
        o_cf = o.clone()
        o_cf[PROC_OFFSET : PROC_OFFSET + PROCEDURAL_DIM] = (
            1.0 - o_cf[PROC_OFFSET : PROC_OFFSET + PROCEDURAL_DIM]
        )
        cf_next, _ = world_model.predict(o_cf, chosen_action)
        v_factual = float(next_vals[chosen_action].item())
        v_cf = float(critic_fn(cf_next.unsqueeze(0)).squeeze(0).item())
        i3 = abs(v_factual - v_cf)

        # WHAM Eq. 4 replay & dream priority
        priority = max(1e-3, 0.40 * float(surprise_i1) + 0.40 * i2 + 0.20 * i3)

        self.last_i1 = float(surprise_i1)
        self.last_i2 = i2
        self.last_i3 = i3
        self.last_priority = priority
        return {
            "i1_surprise": round(float(surprise_i1), 5),
            "i2_affordance": round(i2, 5),
            "i3_counterfactual": round(i3, 5),
            "replay_priority": round(priority, 5),
        }

    def fused_value(self, obs_batch: torch.Tensor, short_value: torch.Tensor, nu: float = 0.85) -> torch.Tensor:
        """WHAM Eq. 8: fuse short-horizon critic value with long-horizon Bottleneck Critic V_chi."""
        v_long = self.bn_critic(obs_batch)
        return nu * short_value + (1.0 - nu) * v_long

    def record_step_and_assign_credit(
        self,
        *,
        obs_t: List[float],
        action_idx: int,
        policy_probs: List[float],
        step_reward: float,
        td_advantage: float,
        value_drop: float,
        surprise_i1: float,
        surprise_ema: float,
        affordance_i2: float,
        thread_resolved: bool = False,
        user_engaged: bool = False,
    ) -> Dict[str, Any]:
        """Update Bottleneck chain, LHCA hindsight estimator, GACA adaptive advantage, and FocalRL repair list."""
        self.step_counter += 1
        self.steps_since_bn += 1
        self.accum_reward_since_bn += (self.gamma ** (self.steps_since_bn - 1)) * float(step_reward)

        # 1. Bottleneck Detection (WHAM Eq. 5): high causal affordance standing above running threshold
        is_bottleneck = affordance_i2 > max(0.015, 1.35 * self.affordance_ema) and self.steps_since_bn >= 2
        self.affordance_ema = 0.85 * self.affordance_ema + 0.15 * affordance_i2

        if is_bottleneck:
            node = BottleneckNode(
                step_idx=self.step_counter,
                obs=list(obs_t),
                action=action_idx,
                affordance_i2=affordance_i2,
                cum_reward_since_prev=self.accum_reward_since_bn,
            )
            self._train_bottleneck_link(node)
            self.bottlenecks.append(node)
            self.accum_reward_since_bn = 0.0
            self.steps_since_bn = 0

        # 2. Store step for LHCA Hindsight attribution
        self.pending_steps.append(
            {
                "obs": list(obs_t),
                "action": action_idx,
                "pi_prob": max(1e-4, float(policy_probs[action_idx])),
                "reward": float(step_reward),
            }
        )
        if thread_resolved or user_engaged or len(self.pending_steps) >= 8:
            self._update_hindsight(thread_resolved=thread_resolved, user_engaged=user_engaged)

        # Compute LHCA credit multiplier rho_t for current step
        with torch.no_grad():
            o = torch.tensor([obs_t], dtype=torch.float32)
            fut = torch.tensor(
                [[float(step_reward), 1.0 if thread_resolved else 0.0, 1.0 if user_engaged else 0.0]],
                dtype=torch.float32,
            )
            h_probs = F.softmax(self.hindsight(o, fut), dim=-1)[0]
            pi_p = max(1e-3, float(policy_probs[action_idx]))
            rho_t = float((h_probs[action_idx].item() / pi_p))
            rho_t = max(0.5, min(2.0, rho_t))
        self.last_rho = rho_t

        # 3. GACA Granularity-Adaptive Credit (mix episode/outcome signal with step TD advantage)
        c_t = surprise_i1 / max(surprise_ema, 1e-4)
        lam_t = min(1.0, 0.5 + 0.25 * min(2.0, c_t))
        self.last_gaca_lambda = lam_t
        episode_bonus = (0.40 if thread_resolved else 0.0) + (0.35 if user_engaged else 0.0) + float(step_reward)
        gaca_adv = (1.0 - lam_t) * episode_bonus + lam_t * float(td_advantage)
        final_advantage = rho_t * gaca_adv

        # 4. FocalRL value-drop detection
        is_focal_drop = value_drop < -0.15
        if is_focal_drop:
            self.focal_repairs.append(
                {
                    "step": self.step_counter,
                    "obs": list(obs_t),
                    "bad_action": action_idx,
                    "value_drop": round(float(value_drop), 4),
                }
            )

        # 5. Heterogeneous action-class ledger
        cls = ACTION_CLASS_MAP[ACTION_NAMES[action_idx]]
        bucket = self.class_credit.setdefault(cls, [])
        bucket.append(round(final_advantage, 4))
        if len(bucket) > 40:
            del bucket[:-40]

        return {
            "is_bottleneck": is_bottleneck,
            "is_focal_drop": is_focal_drop,
            "rho_hindsight": round(rho_t, 4),
            "gaca_lambda": round(lam_t, 4),
            "shaped_advantage": round(final_advantage, 5),
        }

    def _train_bottleneck_link(self, new_node: BottleneckNode) -> None:
        """WHAM Eq. 6: V_chi(s_{i-1}) -> cum_reward_over_gap + gamma^Delta * sg(V_chi(s_i))."""
        if not self.bottlenecks:
            return
        prev = self.bottlenecks[-1]
        delta = max(1, new_node.step_idx - prev.step_idx)
        s_prev = torch.tensor([prev.obs], dtype=torch.float32)
        s_curr = torch.tensor([new_node.obs], dtype=torch.float32)
        with torch.no_grad():
            v_next = self.bn_critic(s_curr)
            target = torch.tensor([new_node.cum_reward_since_prev], dtype=torch.float32) + (self.gamma ** delta) * v_next

        pred = self.bn_critic(s_prev)
        loss = F.mse_loss(pred, target)
        self.bn_opt.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(self.bn_critic.parameters(), 2.0)
        self.bn_opt.step()
        self.bn_updates += 1

    def _update_hindsight(self, *, thread_resolved: bool, user_engaged: bool) -> None:
        if len(self.pending_steps) < 2:
            return
        items = list(self.pending_steps)
        total_ret = sum(x["reward"] for x in items) / len(items)
        fut_vec = [total_ret, 1.0 if thread_resolved else 0.0, 1.0 if user_engaged else 0.0]

        obs_b = torch.tensor([x["obs"] for x in items], dtype=torch.float32)
        fut_b = torch.tensor([fut_vec for _ in items], dtype=torch.float32)
        act_b = torch.tensor([x["action"] for x in items], dtype=torch.long)

        logits = self.hindsight(obs_b, fut_b)
        loss = F.cross_entropy(logits, act_b)
        self.hindsight_opt.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(self.hindsight.parameters(), 2.0)
        self.hindsight_opt.step()
        self.hindsight_updates += 1

    def register_focal_dpo_repair(self, obs_t: Optional[List[float]], bad_action: int) -> None:
        if obs_t is not None and len(obs_t) == self.obs_dim:
            self.focal_repairs.append(
                {"step": self.step_counter, "obs": list(obs_t), "bad_action": bad_action, "value_drop": -0.55}
            )

    def state_dict(self) -> Dict[str, Any]:
        return {
            "bn_critic": self.bn_critic.state_dict(),
            "hindsight": self.hindsight.state_dict(),
            "step_counter": self.step_counter,
            "affordance_ema": self.affordance_ema,
            "bn_updates": self.bn_updates,
            "hindsight_updates": self.hindsight_updates,
            "last_i2": self.last_i2,
            "last_i3": self.last_i3,
            "last_rho": self.last_rho,
        }

    def load_state_dict(self, state: Dict[str, Any]) -> None:
        if "bn_critic" in state:
            self.bn_critic.load_state_dict(state["bn_critic"])
        if "hindsight" in state:
            self.hindsight.load_state_dict(state["hindsight"])
        self.step_counter = int(state.get("step_counter", 0))
        self.affordance_ema = float(state.get("affordance_ema", 0.01))
        self.bn_updates = int(state.get("bn_updates", 0))
        self.hindsight_updates = int(state.get("hindsight_updates", 0))
        self.last_i2 = float(state.get("last_i2", 0.0))
        self.last_i3 = float(state.get("last_i3", 0.0))
        self.last_rho = float(state.get("last_rho", 1.0))

    def telemetry(self) -> Dict[str, Any]:
        cls_means = {
            k: round(sum(v) / len(v), 4) for k, v in self.class_credit.items() if v
        }
        return {
            "i2_affordance": round(self.last_i2, 5),
            "affordance_ema": round(self.affordance_ema, 5),
            "i3_counterfactual": round(self.last_i3, 5),
            "replay_priority": round(self.last_priority, 5),
            "bottleneck_count": len(self.bottlenecks),
            "bn_critic_updates": self.bn_updates,
            "lhca_rho": round(self.last_rho, 4),
            "lhca_updates": self.hindsight_updates,
            "gaca_lambda": round(self.last_gaca_lambda, 4),
            "focal_repairs": len(self.focal_repairs),
            "action_class_credit": cls_means,
        }
