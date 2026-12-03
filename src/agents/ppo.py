"""From-scratch PyTorch PPO (GAE + Clipped Surrogate + Entropy + Action Masking) implementation."""

from __future__ import annotations

from typing import Dict, List, Optional, Tuple

import numpy as np
import torch
from torch.distributions import Categorical
import torch.nn as nn
import torch.nn.functional as F

from src.models import SpatialActorCritic


class RolloutBuffer:
    """On-policy trajectory buffer with Generalized Advantage Estimation (GAE)."""

    def __init__(self) -> None:
        self.spatial_grids: List[np.ndarray] = []
        self.global_feats: List[np.ndarray] = []
        self.budget_states: List[np.ndarray] = []
        self.action_masks: List[np.ndarray] = []
        self.actions: List[int] = []
        self.log_probs: List[float] = []
        self.values: List[float] = []
        self.rewards: List[float] = []
        self.dones: List[float] = []

        self.advantages: Optional[np.ndarray] = None
        self.returns: Optional[np.ndarray] = None

    def clear(self) -> None:
        self.spatial_grids.clear()
        self.global_feats.clear()
        self.budget_states.clear()
        self.action_masks.clear()
        self.actions.clear()
        self.log_probs.clear()
        self.values.clear()
        self.rewards.clear()
        self.dones.clear()
        self.advantages = None
        self.returns = None

    def add(
        self,
        obs: Dict[str, np.ndarray],
        action: int,
        log_prob: float,
        value: float,
        reward: float,
        done: bool,
    ) -> None:
        self.spatial_grids.append(obs["combined_spatial_grid"].copy())
        self.global_feats.append(obs["global_feat"].copy())
        self.budget_states.append(obs["budget_state"].copy())
        self.action_masks.append(obs["action_mask"].astype(np.bool_))
        self.actions.append(int(action))
        self.log_probs.append(float(log_prob))
        self.values.append(float(value))
        self.rewards.append(float(reward))
        self.dones.append(1.0 if done else 0.0)

    def __len__(self) -> int:
        return len(self.rewards)

    def compute_returns_and_advantages(
        self,
        last_value: float,
        gamma: float = 0.99,
        gae_lambda: float = 0.95,
    ) -> Tuple[np.ndarray, np.ndarray]:
        """Compute GAE advantages and discounted returns."""
        n = len(self.rewards)
        advantages = np.zeros((n,), dtype=np.float32)
        gae = 0.0
        for t in reversed(range(n)):
            next_non_terminal = 1.0 - self.dones[t]
            next_val = last_value if t == n - 1 else self.values[t + 1]
            delta = self.rewards[t] + gamma * next_val * next_non_terminal - self.values[t]
            gae = delta + gamma * gae_lambda * next_non_terminal * gae
            advantages[t] = gae

        returns = advantages + np.asarray(self.values, dtype=np.float32)
        self.advantages = advantages
        self.returns = returns
        return advantages, returns

    def get_tensors(self, device: torch.device) -> Dict[str, torch.Tensor]:
        assert self.advantages is not None and self.returns is not None
        return {
            "spatial_grid": torch.from_numpy(np.stack(self.spatial_grids, axis=0)).to(device),
            "global_feat": torch.from_numpy(np.stack(self.global_feats, axis=0)).to(device),
            "budget_state": torch.from_numpy(np.stack(self.budget_states, axis=0)).to(device),
            "action_mask": torch.from_numpy(np.stack(self.action_masks, axis=0)).to(device),
            "actions": torch.tensor(self.actions, dtype=torch.int64, device=device),
            "old_log_probs": torch.tensor(self.log_probs, dtype=torch.float32, device=device),
            "advantages": torch.from_numpy(self.advantages).to(device),
            "returns": torch.from_numpy(self.returns).to(device),
        }


class PPOAgent:
    """Proximal Policy Optimization agent with masked Categorical actions."""

    def __init__(
        self,
        device: torch.device,
        lr: float = 3e-4,
        gamma: float = 0.99,
        gae_lambda: float = 0.95,
        clip_eps: float = 0.2,
        vf_coef: float = 0.5,
        ent_coef: float = 0.02,
        max_grad_norm: float = 0.5,
        update_epochs: int = 4,
        minibatch_size: int = 64,
    ) -> None:
        self.device = device
        self.gamma = float(gamma)
        self.gae_lambda = float(gae_lambda)
        self.clip_eps = float(clip_eps)
        self.vf_coef = float(vf_coef)
        self.ent_coef = float(ent_coef)
        self.max_grad_norm = float(max_grad_norm)
        self.update_epochs = int(update_epochs)
        self.minibatch_size = int(minibatch_size)

        self.actor_critic = SpatialActorCritic().to(device)
        self.optimizer = torch.optim.Adam(self.actor_critic.parameters(), lr=lr)
        self.buffer = RolloutBuffer()

    @torch.no_grad()
    def select_action(
        self,
        obs: Dict[str, np.ndarray],
        deterministic: bool = False,
    ) -> Tuple[int, float, float]:
        """Select valid action and return (action, log_prob, state_value)."""
        was_training = self.actor_critic.training
        self.actor_critic.eval()

        s_grid = torch.from_numpy(obs["combined_spatial_grid"]).unsqueeze(0).to(self.device)
        s_global = torch.from_numpy(obs["global_feat"]).unsqueeze(0).to(self.device)
        s_budget = torch.from_numpy(obs["budget_state"]).unsqueeze(0).to(self.device)
        s_mask = torch.from_numpy(obs["action_mask"].astype(bool)).unsqueeze(0).to(self.device)

        logits, value = self.actor_critic(s_grid, s_global, s_budget, action_mask=s_mask)
        dist = Categorical(logits=logits)
        if deterministic:
            action_t = torch.argmax(logits, dim=-1)
        else:
            action_t = dist.sample()

        log_prob = float(dist.log_prob(action_t).item())
        val_scalar = float(value.squeeze(-1).item())
        if was_training:
            self.actor_critic.train()
        return int(action_t.item()), log_prob, val_scalar

    @torch.no_grad()
    def predict_value(self, obs: Dict[str, np.ndarray]) -> float:
        """Predict scalar state value V(s) for GAE bootstrap."""
        was_training = self.actor_critic.training
        self.actor_critic.eval()
        s_grid = torch.from_numpy(obs["combined_spatial_grid"]).unsqueeze(0).to(self.device)
        s_global = torch.from_numpy(obs["global_feat"]).unsqueeze(0).to(self.device)
        s_budget = torch.from_numpy(obs["budget_state"]).unsqueeze(0).to(self.device)
        _, value = self.actor_critic(s_grid, s_global, s_budget, action_mask=None)
        if was_training:
            self.actor_critic.train()
        return float(value.squeeze(-1).item())

    def compute_ppo_loss(self, batch: Dict[str, torch.Tensor]) -> Dict[str, torch.Tensor]:
        """Compute PPO clipped surrogate loss, value MSE loss, and masked entropy bonus."""
        logits, values = self.actor_critic(
            batch["spatial_grid"],
            batch["global_feat"],
            batch["budget_state"],
            action_mask=batch["action_mask"],
        )
        dist = Categorical(logits=logits)
        new_log_probs = dist.log_prob(batch["actions"])
        entropy = dist.entropy().mean()

        adv = batch["advantages"]
        if adv.numel() > 1:
            adv = (adv - adv.mean()) / (adv.std(unbiased=False) + 1e-8)

        ratio = torch.exp(new_log_probs - batch["old_log_probs"])
        surr1 = ratio * adv
        surr2 = torch.clamp(ratio, 1.0 - self.clip_eps, 1.0 + self.clip_eps) * adv
        policy_loss = -torch.min(surr1, surr2).mean()

        value_loss = 0.5 * F.mse_loss(values.squeeze(-1), batch["returns"])
        total_loss = policy_loss + self.vf_coef * value_loss - self.ent_coef * entropy
        return {
            "total_loss": total_loss,
            "policy_loss": policy_loss,
            "value_loss": value_loss,
            "entropy": entropy,
        }

    def update(self, last_value: float, rng: np.random.Generator) -> Dict[str, float]:
        """Run K epochs of minibatch PPO updates over the collected rollout buffer."""
        if len(self.buffer) == 0:
            return {"total_loss": 0.0, "policy_loss": 0.0, "value_loss": 0.0, "entropy": 0.0}

        self.buffer.compute_returns_and_advantages(
            last_value=last_value,
            gamma=self.gamma,
            gae_lambda=self.gae_lambda,
        )
        tensors = self.buffer.get_tensors(self.device)
        n = len(self.buffer)
        self.actor_critic.train()

        metrics = {"total_loss": 0.0, "policy_loss": 0.0, "value_loss": 0.0, "entropy": 0.0}
        num_updates = 0

        for _ in range(self.update_epochs):
            perm = rng.permutation(n)
            for start in range(0, n, self.minibatch_size):
                mb_idx = torch.from_numpy(perm[start : start + self.minibatch_size]).to(
                    self.device, dtype=torch.long
                )
                mb = {k: v[mb_idx] for k, v in tensors.items()}
                loss_dict = self.compute_ppo_loss(mb)

                self.optimizer.zero_grad()
                loss_dict["total_loss"].backward()
                nn.utils.clip_grad_norm_(self.actor_critic.parameters(), self.max_grad_norm)
                self.optimizer.step()

                for k in metrics:
                    metrics[k] += float(loss_dict[k].item())
                num_updates += 1

        self.buffer.clear()
        if num_updates > 0:
            for k in metrics:
                metrics[k] /= float(num_updates)
        return metrics

    def state_dict(self) -> Dict[str, object]:
        return {
            "actor_critic": self.actor_critic.state_dict(),
            "optimizer": self.optimizer.state_dict(),
        }

    def load_state_dict(self, state: Dict[str, object]) -> None:
        self.actor_critic.load_state_dict(state["actor_critic"])  # type: ignore[arg-type]
        if "optimizer" in state:
            self.optimizer.load_state_dict(state["optimizer"])  # type: ignore[arg-type]
