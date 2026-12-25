from __future__ import annotations

import random
from collections import deque
from dataclasses import dataclass
from typing import Deque, List, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

from app.brain.encoder import NUM_ACTIONS, OBS_DIM


@dataclass
class Transition:
    obs: List[float]
    action: int
    reward: float
    next_obs: List[float]
    priority: float = 1.0


class _TransitionMLP(nn.Module):
    """Residual transition model: predicts next obs = obs + delta(obs, action)."""

    def __init__(self, obs_dim: int = OBS_DIM, num_actions: int = NUM_ACTIONS, hidden_dim: int = 96):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(obs_dim + num_actions, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.SiLU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.SiLU(),
            nn.Linear(hidden_dim, obs_dim),
        )
        nn.init.uniform_(self.net[-1].weight, -0.02, 0.02)
        nn.init.zeros_(self.net[-1].bias)

    def forward(self, obs: torch.Tensor, action_onehot: torch.Tensor) -> torch.Tensor:
        return obs + self.net(torch.cat([obs, action_onehot], dim=-1))


class _RewardHead(nn.Module):
    """Predicts the intrinsic reward of (obs, action). Lets her plan and dream with imagined rewards."""

    def __init__(self, obs_dim: int = OBS_DIM, num_actions: int = NUM_ACTIONS, hidden_dim: int = 64):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(obs_dim + num_actions, hidden_dim),
            nn.SiLU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.SiLU(),
            nn.Linear(hidden_dim, 1),
        )

    def forward(self, obs: torch.Tensor, action_onehot: torch.Tensor) -> torch.Tensor:
        return self.net(torch.cat([obs, action_onehot], dim=-1)).squeeze(-1)


class EnsembleWorldModel(nn.Module):
    """K-member action-conditioned ensemble + learned reward head.

    - Surprise              = MSE(mean prediction, what actually happened)
    - Epistemic uncertainty = variance across ensemble members (real curiosity)
    - Reward head           = learned estimate of intrinsic reward, used for imagined rollouts
    """

    def __init__(
        self,
        obs_dim: int = OBS_DIM,
        num_actions: int = NUM_ACTIONS,
        hidden_dim: int = 96,
        ensemble_size: int = 3,
        lr: float = 3e-3,
    ):
        super().__init__()
        self.obs_dim = obs_dim
        self.num_actions = num_actions
        self.ensemble_size = ensemble_size
        self.models = nn.ModuleList(
            [_TransitionMLP(obs_dim, num_actions, hidden_dim) for _ in range(ensemble_size)]
        )
        self.reward_head = _RewardHead(obs_dim, num_actions)
        self.optimizer = torch.optim.Adam(self.parameters(), lr=lr)
        self.replay: Deque[Transition] = deque(maxlen=1000)
        self.total_updates: int = 0
        self.last_loss: float = 0.0
        self.last_reward_loss: float = 0.0

    def _onehot(self, action_idx: torch.Tensor) -> torch.Tensor:
        return F.one_hot(action_idx, num_classes=self.num_actions).float()

    @torch.no_grad()
    def predict_batch(
        self, obs_b: torch.Tensor, action_b: torch.Tensor
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """obs_b (B, D), action_b (B,) -> mean next obs (B, D), epistemic var (B,), predicted reward (B,)."""
        a = self._onehot(action_b)
        preds = torch.stack([m(obs_b, a) for m in self.models], dim=0)  # (K, B, D)
        mean = preds.mean(dim=0)
        epistemic = preds.var(dim=0, unbiased=False).mean(dim=-1)
        reward = self.reward_head(obs_b, a)
        return mean, epistemic, reward

    @torch.no_grad()
    def predict_all_actions(self, obs: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Counterfactual sweep: predict the consequence of every action from one state."""
        obs_b = obs.unsqueeze(0).expand(self.num_actions, -1)
        return self.predict_batch(obs_b, torch.arange(self.num_actions))

    @torch.no_grad()
    def predict(self, obs: torch.Tensor, action_idx: int) -> Tuple[torch.Tensor, float]:
        if obs.dim() == 1:
            obs = obs.unsqueeze(0)
        mean, epi, _ = self.predict_batch(obs, torch.tensor([action_idx], dtype=torch.long))
        return mean[0], float(epi[0].item())

    @torch.no_grad()
    def compute_surprise(self, obs_t: List[float], action_idx: int, obs_next: List[float]) -> Tuple[float, float]:
        o_t = torch.tensor(obs_t, dtype=torch.float32)
        o_next = torch.tensor(obs_next, dtype=torch.float32)
        mean_pred, epistemic = self.predict(o_t, action_idx)
        return float(F.mse_loss(mean_pred, o_next).item()), epistemic

    def add_transition(
        self,
        obs_t: List[float],
        action_idx: int,
        reward: float,
        obs_next: List[float],
        priority: float = 1.0,
    ) -> None:
        self.replay.append(
            Transition(
                obs=list(obs_t),
                action=action_idx,
                reward=float(reward),
                next_obs=list(obs_next),
                priority=max(0.05, float(priority)),
            )
        )

    def sample_prioritized(self, k: int) -> List[Transition]:
        pool = list(self.replay)
        if not pool:
            return []
        weights = [max(0.05, t.priority) for t in pool]
        return random.choices(pool, weights=weights, k=k)

    def train_step(self, batch_size: int = 16, steps: int = 1) -> float:
        if not self.replay:
            return 0.0

        losses: List[float] = []
        pool_len = len(self.replay)
        for _ in range(steps):
            self.optimizer.zero_grad()
            dyn_loss = torch.tensor(0.0)
            k = min(batch_size, pool_len)
            for model in self.models:
                # WHAM prioritized + bootstrapped sampling focuses learning on causal bottleneck moments
                batch = self.sample_prioritized(k)
                obs_b = torch.tensor([t.obs for t in batch], dtype=torch.float32)
                act_b = self._onehot(torch.tensor([t.action for t in batch], dtype=torch.long))
                next_b = torch.tensor([t.next_obs for t in batch], dtype=torch.float32)
                dyn_loss = dyn_loss + F.mse_loss(model(obs_b, act_b), next_b)

            rb = self.sample_prioritized(k)
            r_obs = torch.tensor([t.obs for t in rb], dtype=torch.float32)
            r_act = self._onehot(torch.tensor([t.action for t in rb], dtype=torch.long))
            r_tgt = torch.tensor([t.reward for t in rb], dtype=torch.float32)
            reward_loss = F.mse_loss(self.reward_head(r_obs, r_act), r_tgt)

            loss = dyn_loss / self.ensemble_size + 0.5 * reward_loss
            loss.backward()
            torch.nn.utils.clip_grad_norm_(self.parameters(), max_norm=2.0)
            self.optimizer.step()
            self.total_updates += 1
            losses.append(float((dyn_loss / self.ensemble_size).item()))
            self.last_reward_loss = float(reward_loss.item())

        self.last_loss = sum(losses) / len(losses)
        return self.last_loss
