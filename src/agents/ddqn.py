"""From-scratch PyTorch Double DQN implementation with Invalid Action Masking."""

from __future__ import annotations

from typing import Dict, Optional, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from src.models import SpatialQNet


class ReplayBuffer:
    """Fixed-size circular replay buffer storing complete POMDP spatial-memory transitions."""

    def __init__(
        self,
        capacity: int = 50000,
        grid_shape: Tuple[int, int, int] = (51, 8, 4),
        global_dim: int = 65,
        budget_dim: int = 4,
        num_actions: int = 34,
    ) -> None:
        self.capacity = int(capacity)
        self.ptr = 0
        self.size = 0

        self.spatial_grid = np.zeros((self.capacity, *grid_shape), dtype=np.float32)
        self.global_feat = np.zeros((self.capacity, global_dim), dtype=np.float32)
        self.budget_state = np.zeros((self.capacity, budget_dim), dtype=np.float32)
        self.action_mask = np.zeros((self.capacity, num_actions), dtype=np.bool_)

        self.actions = np.zeros((self.capacity,), dtype=np.int64)
        self.rewards = np.zeros((self.capacity,), dtype=np.float32)
        self.dones = np.zeros((self.capacity,), dtype=np.float32)

        self.next_spatial_grid = np.zeros((self.capacity, *grid_shape), dtype=np.float32)
        self.next_global_feat = np.zeros((self.capacity, global_dim), dtype=np.float32)
        self.next_budget_state = np.zeros((self.capacity, budget_dim), dtype=np.float32)
        self.next_action_mask = np.zeros((self.capacity, num_actions), dtype=np.bool_)

    def add(
        self,
        obs: Dict[str, np.ndarray],
        action: int,
        reward: float,
        next_obs: Dict[str, np.ndarray],
        done: bool,
    ) -> None:
        i = self.ptr
        self.spatial_grid[i] = obs["combined_spatial_grid"]
        self.global_feat[i] = obs["global_feat"]
        self.budget_state[i] = obs["budget_state"]
        self.action_mask[i] = obs["action_mask"].astype(np.bool_)

        self.actions[i] = int(action)
        self.rewards[i] = float(reward)
        self.dones[i] = 1.0 if done else 0.0

        self.next_spatial_grid[i] = next_obs["combined_spatial_grid"]
        self.next_global_feat[i] = next_obs["global_feat"]
        self.next_budget_state[i] = next_obs["budget_state"]
        self.next_action_mask[i] = next_obs["action_mask"].astype(np.bool_)

        self.ptr = (self.ptr + 1) % self.capacity
        self.size = min(self.size + 1, self.capacity)

    def sample(
        self, batch_size: int, device: torch.device, rng: np.random.Generator
    ) -> Dict[str, torch.Tensor]:
        idx = rng.integers(0, self.size, size=batch_size)
        return {
            "spatial_grid": torch.from_numpy(self.spatial_grid[idx]).to(device),
            "global_feat": torch.from_numpy(self.global_feat[idx]).to(device),
            "budget_state": torch.from_numpy(self.budget_state[idx]).to(device),
            "action_mask": torch.from_numpy(self.action_mask[idx]).to(device),
            "actions": torch.from_numpy(self.actions[idx]).to(device),
            "rewards": torch.from_numpy(self.rewards[idx]).to(device),
            "dones": torch.from_numpy(self.dones[idx]).to(device),
            "next_spatial_grid": torch.from_numpy(self.next_spatial_grid[idx]).to(device),
            "next_global_feat": torch.from_numpy(self.next_global_feat[idx]).to(device),
            "next_budget_state": torch.from_numpy(self.next_budget_state[idx]).to(device),
            "next_action_mask": torch.from_numpy(self.next_action_mask[idx]).to(device),
        }

    def __len__(self) -> int:
        return self.size


class DDQNAgent:
    """Double DQN agent with valid-action-masked epsilon-greedy exploration and TD targets."""

    def __init__(
        self,
        device: torch.device,
        lr: float = 3e-4,
        gamma: float = 0.99,
        target_update_freq: int = 250,
        grad_clip: float = 5.0,
        buffer_capacity: int = 50000,
    ) -> None:
        self.device = device
        self.gamma = float(gamma)
        self.target_update_freq = int(target_update_freq)
        self.grad_clip = float(grad_clip)

        self.online_net = SpatialQNet().to(device)
        self.target_net = SpatialQNet().to(device)
        self.target_net.load_state_dict(self.online_net.state_dict())
        self.target_net.eval()

        self.optimizer = torch.optim.Adam(self.online_net.parameters(), lr=lr)
        self.buffer = ReplayBuffer(capacity=buffer_capacity)
        self.update_steps = 0

    @torch.no_grad()
    def select_action(
        self,
        obs: Dict[str, np.ndarray],
        epsilon: float = 0.0,
        rng: Optional[np.random.Generator] = None,
    ) -> int:
        """Select a valid action using masked epsilon-greedy policy."""
        mask_np = obs["action_mask"].astype(bool)
        valid_actions = np.flatnonzero(mask_np)
        if valid_actions.size == 0:
            raise RuntimeError("No valid actions available in action_mask.")

        if epsilon > 0.0:
            rand_val = float(rng.random()) if rng is not None else float(np.random.random())
            if rand_val < epsilon:
                if rng is not None:
                    return int(rng.choice(valid_actions))
                return int(np.random.choice(valid_actions))

        was_training = self.online_net.training
        self.online_net.eval()
        s_grid = torch.from_numpy(obs["combined_spatial_grid"]).unsqueeze(0).to(self.device)
        s_global = torch.from_numpy(obs["global_feat"]).unsqueeze(0).to(self.device)
        s_budget = torch.from_numpy(obs["budget_state"]).unsqueeze(0).to(self.device)
        s_mask = torch.from_numpy(mask_np).unsqueeze(0).to(self.device)
        q_vals = self.online_net(s_grid, s_global, s_budget, action_mask=s_mask)
        if was_training:
            self.online_net.train()
        return int(torch.argmax(q_vals, dim=-1).item())

    def compute_td_loss(self, batch: Dict[str, torch.Tensor]) -> torch.Tensor:
        """Compute Double DQN Smooth-L1 TD loss with masked next-action selection."""
        q_all = self.online_net(
            batch["spatial_grid"],
            batch["global_feat"],
            batch["budget_state"],
            action_mask=batch["action_mask"],
        )
        q_selected = q_all.gather(1, batch["actions"].unsqueeze(1)).squeeze(1)

        with torch.no_grad():
            next_online_q = self.online_net(
                batch["next_spatial_grid"],
                batch["next_global_feat"],
                batch["next_budget_state"],
                action_mask=batch["next_action_mask"],
            )
            best_next_actions = next_online_q.argmax(dim=1, keepdim=True)
            next_target_q = self.target_net(
                batch["next_spatial_grid"],
                batch["next_global_feat"],
                batch["next_budget_state"],
                action_mask=batch["next_action_mask"],
            )
            target_q_selected = next_target_q.gather(1, best_next_actions).squeeze(1)
            td_target = batch["rewards"] + self.gamma * (1.0 - batch["dones"]) * target_q_selected

        return F.smooth_l1_loss(q_selected, td_target)

    def update(self, batch_size: int, rng: np.random.Generator) -> Optional[float]:
        """Sample a minibatch from replay buffer and run one gradient step."""
        if len(self.buffer) < batch_size:
            return None
        self.online_net.train()
        batch = self.buffer.sample(batch_size, self.device, rng)
        loss = self.compute_td_loss(batch)

        self.optimizer.zero_grad()
        loss.backward()
        nn.utils.clip_grad_norm_(self.online_net.parameters(), self.grad_clip)
        self.optimizer.step()

        self.update_steps += 1
        if self.update_steps % self.target_update_freq == 0:
            self.target_net.load_state_dict(self.online_net.state_dict())

        return float(loss.item())

    def state_dict(self) -> Dict[str, object]:
        return {
            "online_net": self.online_net.state_dict(),
            "target_net": self.target_net.state_dict(),
            "optimizer": self.optimizer.state_dict(),
            "update_steps": self.update_steps,
        }

    def load_state_dict(self, state: Dict[str, object]) -> None:
        self.online_net.load_state_dict(state["online_net"])  # type: ignore[arg-type]
        if "target_net" in state:
            self.target_net.load_state_dict(state["target_net"])  # type: ignore[arg-type]
        if "optimizer" in state:
            self.optimizer.load_state_dict(state["optimizer"])  # type: ignore[arg-type]
        self.update_steps = int(state.get("update_steps", 0))  # type: ignore[arg-type]
