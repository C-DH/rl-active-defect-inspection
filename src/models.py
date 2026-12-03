"""Neural network architectures for Stage 1 Visual Encoders and Stage 2 RL Policies."""

from __future__ import annotations

from typing import Dict, Optional, Tuple

import torch
import torch.nn as nn


MASK_LOGIT_VALUE: float = -1e8


def apply_action_mask(scores: torch.Tensor, action_mask: Optional[torch.Tensor]) -> torch.Tensor:
    """Mask invalid actions with a large negative constant (-1e8)."""
    if action_mask is None:
        return scores
    mask_bool = action_mask.bool()
    return scores.masked_fill(~mask_bool, MASK_LOGIT_VALUE)


class GlobalCNN(nn.Module):
    """Stage 1 Global low-resolution encoder (3x64x32 -> global feat, prob, 16x8x4 spatial map)."""

    def __init__(self, in_channels: int = 3, spatial_channels: int = 16) -> None:
        super().__init__()
        self.backbone = nn.Sequential(
            nn.Conv2d(in_channels, 16, kernel_size=3, stride=2, padding=1),
            nn.BatchNorm2d(16),
            nn.ReLU(inplace=True),
            nn.Conv2d(16, 32, kernel_size=3, stride=2, padding=1),
            nn.BatchNorm2d(32),
            nn.ReLU(inplace=True),
            nn.Conv2d(32, 64, kernel_size=3, stride=2, padding=1),
            nn.BatchNorm2d(64),
            nn.ReLU(inplace=True),
        )
        # Spatial map branch preserving 8x4 location cues
        self.spatial_proj = nn.Sequential(
            nn.Conv2d(64, spatial_channels, kernel_size=1, stride=1, padding=0),
            nn.BatchNorm2d(spatial_channels),
            nn.ReLU(inplace=True),
        )
        # Auxiliary grid head used in Stage 1 training to supervise F_global_map
        self.aux_grid_head = nn.Conv2d(spatial_channels, 1, kernel_size=1, stride=1, padding=0)

        # Global classification branch
        self.global_pool = nn.AdaptiveAvgPool2d(1)
        self.global_head = nn.Linear(64, 1)

    def forward(self, x: torch.Tensor) -> Dict[str, torch.Tensor]:
        """Forward pass on global view tensor (B, 3, 64, 32)."""
        u_spatial = self.backbone(x)  # (B, 64, 8, 4)
        f_global_map = self.spatial_proj(u_spatial)  # (B, 16, 8, 4)
        grid_logits = self.aux_grid_head(f_global_map).squeeze(1)  # (B, 8, 4)

        g = self.global_pool(u_spatial).flatten(1)  # (B, 64)
        logit_global = self.global_head(g)  # (B, 1)
        p_global = torch.sigmoid(logit_global)  # (B, 1)
        return {
            "g": g,
            "logit_global": logit_global,
            "p_global": p_global,
            "f_global_map": f_global_map,
            "grid_logits": grid_logits,
        }


class PatchCNN(nn.Module):
    """Stage 1 High-resolution patch encoder with strict serial 31-dim bottleneck."""

    def __init__(self, in_channels: int = 3, bottleneck_dim: int = 31) -> None:
        super().__init__()
        self.backbone = nn.Sequential(
            nn.Conv2d(in_channels, 16, kernel_size=3, stride=2, padding=1),
            nn.BatchNorm2d(16),
            nn.ReLU(inplace=True),
            nn.Conv2d(16, 32, kernel_size=3, stride=2, padding=1),
            nn.BatchNorm2d(32),
            nn.ReLU(inplace=True),
            nn.Conv2d(32, 64, kernel_size=3, stride=2, padding=1),
            nn.BatchNorm2d(64),
            nn.ReLU(inplace=True),
        )
        self.pool = nn.AdaptiveAvgPool2d(1)
        self.bottleneck = nn.Sequential(
            nn.Linear(64, bottleneck_dim),
            nn.ReLU(inplace=True),
        )
        self.classifier = nn.Linear(bottleneck_dim, 1)

    def forward(self, x: torch.Tensor) -> Dict[str, torch.Tensor]:
        """Forward pass on patch tensor (B, 3, 64, 64)."""
        feat_map = self.backbone(x)
        h = self.pool(feat_map).flatten(1)  # (B, 64)
        z = self.bottleneck(h)  # (B, 31)
        logit = self.classifier(z)  # (B, 1)
        prob = torch.sigmoid(logit)  # (B, 1)
        return {
            "z": z,
            "logit": logit,
            "prob": prob,
        }


class SpatialStateEncoder(nn.Module):
    """Shared spatial-memory state encoder for Stage 2 RL policies."""

    def __init__(
        self,
        spatial_in_channels: int = 51,
        global_feat_dim: int = 65,
        budget_dim: int = 4,
        grid_rows: int = 8,
        grid_cols: int = 4,
        hidden_dim: int = 128,
    ) -> None:
        super().__init__()
        self.spatial_conv = nn.Sequential(
            nn.Conv2d(spatial_in_channels, 64, kernel_size=3, stride=1, padding=1),
            nn.ReLU(inplace=True),
            nn.Conv2d(64, 32, kernel_size=3, stride=1, padding=1),
            nn.ReLU(inplace=True),
        )
        flat_dim = 32 * grid_rows * grid_cols  # 1024 for 8x4
        self.spatial_fc = nn.Sequential(
            nn.Flatten(),
            nn.Linear(flat_dim, hidden_dim),
            nn.ReLU(inplace=True),
        )
        joint_in_dim = hidden_dim + global_feat_dim + budget_dim  # 128 + 65 + 4 = 197
        self.joint_fc = nn.Sequential(
            nn.Linear(joint_in_dim, hidden_dim),
            nn.ReLU(inplace=True),
        )

    def forward(
        self,
        combined_spatial_grid: torch.Tensor,
        global_feat: torch.Tensor,
        budget_state: torch.Tensor,
    ) -> torch.Tensor:
        """Encode 51x8x4 spatial grid, 65-dim global feat, and 4-dim budget into 128-dim vector."""
        spatial_feat = self.spatial_conv(combined_spatial_grid)
        e_spatial = self.spatial_fc(spatial_feat)  # (B, 128)
        joint_in = torch.cat([e_spatial, global_feat, budget_state], dim=-1)  # (B, 197)
        return self.joint_fc(joint_in)  # (B, 128)


class SpatialQNet(nn.Module):
    """Non-recurrent Q-Network for Double DQN over 34 discrete actions."""

    def __init__(
        self,
        spatial_in_channels: int = 51,
        global_feat_dim: int = 65,
        budget_dim: int = 4,
        num_actions: int = 34,
        grid_rows: int = 8,
        grid_cols: int = 4,
    ) -> None:
        super().__init__()
        self.encoder = SpatialStateEncoder(
            spatial_in_channels=spatial_in_channels,
            global_feat_dim=global_feat_dim,
            budget_dim=budget_dim,
            grid_rows=grid_rows,
            grid_cols=grid_cols,
            hidden_dim=128,
        )
        self.q_head = nn.Linear(128, num_actions)

    def forward(
        self,
        combined_spatial_grid: torch.Tensor,
        global_feat: torch.Tensor,
        budget_state: torch.Tensor,
        action_mask: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        """Compute masked Q-values (B, 34)."""
        h_joint = self.encoder(combined_spatial_grid, global_feat, budget_state)
        q_values = self.q_head(h_joint)
        return apply_action_mask(q_values, action_mask)


class SpatialActorCritic(nn.Module):
    """Non-recurrent Actor-Critic network for PPO over 34 discrete actions."""

    def __init__(
        self,
        spatial_in_channels: int = 51,
        global_feat_dim: int = 65,
        budget_dim: int = 4,
        num_actions: int = 34,
        grid_rows: int = 8,
        grid_cols: int = 4,
    ) -> None:
        super().__init__()
        self.encoder = SpatialStateEncoder(
            spatial_in_channels=spatial_in_channels,
            global_feat_dim=global_feat_dim,
            budget_dim=budget_dim,
            grid_rows=grid_rows,
            grid_cols=grid_cols,
            hidden_dim=128,
        )
        self.actor_head = nn.Linear(128, num_actions)
        self.critic_head = nn.Linear(128, 1)

    def forward(
        self,
        combined_spatial_grid: torch.Tensor,
        global_feat: torch.Tensor,
        budget_state: torch.Tensor,
        action_mask: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """Return masked action logits (B, 34) and state value (B, 1)."""
        h_joint = self.encoder(combined_spatial_grid, global_feat, budget_state)
        logits = apply_action_mask(self.actor_head(h_joint), action_mask)
        value = self.critic_head(h_joint)
        return logits, value
