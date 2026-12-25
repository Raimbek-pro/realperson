"""Titans: Learning to Memorize at Test Time (Behrouz, Zhong, Mirrokni — NeurIPS 2025).

Implements a lightweight neural long-term memory module M_t whose weights update LIVE at
inference/test time via associative surprise gradient + surprise momentum S_t + adaptive
forgetting gate alpha_t, paired with data-independent Persistent Memory parameters.
"""

from __future__ import annotations

from typing import Any, Dict, List, Sequence, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F


class TitansNeuralMemory(nn.Module):
    """Test-time plastic associative memory M_t + Persistent Memory P.

    Update equations (Titans §3.1):
        ell_t = || M_{t-1}(k_t) - v_t ||_2^2
        S_t   = eta * S_{t-1} - theta_t * grad_M(ell_t)     (surprise momentum)
        M_t   = (1 - alpha_t) * M_{t-1} + S_t               (adaptive forgetting)
    """

    def __init__(
        self,
        dim: int = 32,
        hidden_dim: int = 64,
        persistent_dim: int = 8,
        eta: float = 0.80,
        base_lr: float = 0.06,
        base_decay: float = 0.005,
    ):
        super().__init__()
        self.dim = dim
        self.hidden_dim = hidden_dim
        self.persistent_dim = persistent_dim
        self.eta = eta
        self.base_lr = base_lr
        self.base_decay = base_decay

        # Fixed projections (slow meta-parameters) mapping input x_t -> key, value, query
        self.w_key = nn.Linear(dim, dim, bias=False)
        self.w_val = nn.Linear(dim, dim, bias=False)
        self.w_qry = nn.Linear(dim, dim, bias=False)

        # Persistent Memory: data-independent learnable identity/task prior
        self.persistent = nn.Parameter(torch.randn(persistent_dim) * 0.05)

        # Fast-weight Neural Long-Term Memory MLP M_t (updated at test time via S_t & alpha_t)
        self.mem_w1 = nn.Parameter(torch.randn(hidden_dim, dim) * 0.08)
        self.mem_b1 = nn.Parameter(torch.zeros(hidden_dim))
        self.mem_w2 = nn.Parameter(torch.randn(dim, hidden_dim) * 0.08)
        self.mem_b2 = nn.Parameter(torch.zeros(dim))

        # Momentum buffers S_t matching M_t parameters
        self.register_buffer("mom_w1", torch.zeros_like(self.mem_w1))
        self.register_buffer("mom_b1", torch.zeros_like(self.mem_b1))
        self.register_buffer("mom_w2", torch.zeros_like(self.mem_w2))
        self.register_buffer("mom_b2", torch.zeros_like(self.mem_b2))

        self.test_time_updates: int = 0
        self.last_associative_surprise: float = 0.0
        self.surprise_ema: float = 0.10

    def _forward_fast_memory(self, z: torch.Tensor) -> torch.Tensor:
        h = F.silu(F.linear(z, self.mem_w1, self.mem_b1))
        return F.linear(h, self.mem_w2, self.mem_b2)

    @torch.no_grad()
    def retrieve(self, sem_vec: Sequence[float]) -> List[float]:
        x = torch.tensor(list(sem_vec), dtype=torch.float32)
        q = F.normalize(self.w_qry(x), dim=-1, eps=1e-6)
        out = self._forward_fast_memory(q)
        return [float(v) for v in out]

    def retrieve_and_memorize(self, sem_vec: Sequence[float]) -> Dict[str, Any]:
        """Read from M_{t-1} using query q_t, then update M_t at test time proportional to surprise."""
        x = torch.tensor(list(sem_vec), dtype=torch.float32)

        with torch.no_grad():
            q = F.normalize(self.w_qry(x), dim=-1, eps=1e-6)
            retrieved = self._forward_fast_memory(q)
            k = F.normalize(self.w_key(x), dim=-1, eps=1e-6)
            v = self.w_val(x).detach()

        # Compute associative surprise loss & exact gradients w.r.t. fast memory weights M_{t-1}
        fast_params: Tuple[nn.Parameter, ...] = (self.mem_w1, self.mem_b1, self.mem_w2, self.mem_b2)
        pred_v = self._forward_fast_memory(k)
        loss = F.mse_loss(pred_v, v)
        grads = torch.autograd.grad(loss, fast_params, retain_graph=False, create_graph=False)

        assoc_surprise = float(loss.item())
        self.last_associative_surprise = assoc_surprise
        self.surprise_ema = 0.85 * self.surprise_ema + 0.15 * assoc_surprise

        # Surprise-proportional step size theta_t & capacity-aware forgetting alpha_t
        rel_surprise = min(3.0, assoc_surprise / max(self.surprise_ema, 1e-4))
        theta_t = self.base_lr * (0.4 + 0.6 * rel_surprise)

        with torch.no_grad():
            weight_norm = float(torch.norm(self.mem_w1).item() + torch.norm(self.mem_w2).item())
            saturation = min(1.0, weight_norm / 18.0)
            alpha_t = self.base_decay * (0.5 + 1.5 * saturation)

            moms = (self.mom_w1, self.mom_b1, self.mom_w2, self.mom_b2)
            for param, mom, g in zip(fast_params, moms, grads):
                g_clipped = g.clamp(-1.0, 1.0)
                mom.mul_(self.eta).sub_(g_clipped, alpha=theta_t)
                param.mul_(1.0 - alpha_t).add_(mom)

        self.test_time_updates += 1
        return {
            "retrieved": [round(float(val), 5) for val in retrieved],
            "associative_surprise": round(assoc_surprise, 5),
            "theta_t": round(theta_t, 5),
            "alpha_t": round(alpha_t, 5),
            "memory_norm": round(weight_norm, 3),
            "updates": self.test_time_updates,
        }

    def telemetry(self) -> Dict[str, Any]:
        norm = float((torch.norm(self.mem_w1) + torch.norm(self.mem_w2)).item())
        return {
            "updates": self.test_time_updates,
            "associative_surprise": round(self.last_associative_surprise, 5),
            "surprise_ema": round(self.surprise_ema, 5),
            "memory_norm": round(norm, 3),
        }
