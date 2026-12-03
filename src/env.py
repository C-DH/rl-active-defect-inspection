"""Custom Gymnasium POMDP environment for Cost-Aware Active Visual Defect Inspection."""

from __future__ import annotations

from typing import Any, Dict, List, Optional, Tuple

import gymnasium as gym
from gymnasium import spaces
import numpy as np
import torch

from src.dataset import (
    GRID_COLS,
    GRID_ROWS,
    extract_patch,
    make_global_view,
)


ACTION_DECLARE_GOOD = 32
ACTION_DECLARE_DEFECT = 33
NUM_PATCHES = GRID_ROWS * GRID_COLS  # 32
NUM_ACTIONS = NUM_PATCHES + 2  # 34


class DefectInspectionEnv(gym.Env):
    """POMDP Environment supporting both cached Stage-2 RL training and live On-Demand test inference."""

    metadata = {"render_modes": []}

    def __init__(
        self,
        data_source: Dict[str, Any],
        mode: str = "cached",
        global_cnn: Optional[torch.nn.Module] = None,
        patch_cnn: Optional[torch.nn.Module] = None,
        device: Optional[torch.device] = None,
        max_glimpses: int = 8,
        lambda_cost: float = 0.03,
        beta_shaping: float = 0.2,
        defect_sample_prob: float = 0.35,
        balanced_sampling: bool = True,
        use_global_spatial_map: bool = True,
        run_global_cnn: bool = True,
        tp_reward: float = 1.2,
        tn_reward: float = 1.0,
        fp_reward: float = -1.0,
        fn_reward: float = -1.2,
    ) -> None:
        super().__init__()
        if mode not in ("cached", "on_demand"):
            raise ValueError(f"mode must be 'cached' or 'on_demand', got '{mode}'")
        if mode == "on_demand" and patch_cnn is None:
            raise ValueError("on_demand mode requires patch_cnn module.")
        if mode == "on_demand" and run_global_cnn and global_cnn is None:
            raise ValueError("on_demand mode with run_global_cnn=True requires global_cnn module.")

        self.data = data_source
        self.mode = mode
        self.global_cnn = global_cnn
        self.patch_cnn = patch_cnn
        self.run_global_cnn = bool(run_global_cnn)
        self.device = device or torch.device("cpu")
        if self.global_cnn is not None:
            self.global_cnn.eval()
        if self.patch_cnn is not None:
            self.patch_cnn.eval()

        self.max_glimpses = int(max_glimpses)
        self.lambda_cost = float(lambda_cost)
        self.beta_shaping = float(beta_shaping)
        self.defect_sample_prob = float(defect_sample_prob)
        self.balanced_sampling = bool(balanced_sampling)
        self.use_global_spatial_map = bool(use_global_spatial_map)

        self.tp_reward = float(tp_reward)
        self.tn_reward = float(tn_reward)
        self.fp_reward = float(fp_reward)
        self.fn_reward = float(fn_reward)

        self.num_samples = int(self.data["y_img"].shape[0])
        y_img_np = self.data["y_img"].cpu().numpy()
        self.normal_indices = np.where(y_img_np == 0)[0]
        self.defect_indices = np.where(y_img_np == 1)[0]

        self.action_space = spaces.Discrete(NUM_ACTIONS)
        self.observation_space = spaces.Dict(
            {
                "combined_spatial_grid": spaces.Box(
                    low=-np.inf,
                    high=np.inf,
                    shape=(51, GRID_ROWS, GRID_COLS),
                    dtype=np.float32,
                ),
                "global_feat": spaces.Box(
                    low=-np.inf,
                    high=np.inf,
                    shape=(65,),
                    dtype=np.float32,
                ),
                "budget_state": spaces.Box(
                    low=0.0,
                    high=1.0,
                    shape=(4,),
                    dtype=np.float32,
                ),
                "action_mask": spaces.Box(
                    low=0,
                    high=1,
                    shape=(NUM_ACTIONS,),
                    dtype=np.int8,
                ),
            }
        )

        # Episode state buffers
        self.current_idx: int = 0
        self.current_y_img: int = 0
        self.current_y_grid: np.ndarray = np.zeros((GRID_ROWS, GRID_COLS), dtype=np.float32)
        self.memory_grid: np.ndarray = np.zeros((35, GRID_ROWS, GRID_COLS), dtype=np.float32)
        self.f_global_map: np.ndarray = np.zeros((16, GRID_ROWS, GRID_COLS), dtype=np.float32)
        self.global_feat: np.ndarray = np.zeros((65,), dtype=np.float32)
        self.action_mask: np.ndarray = np.ones((NUM_ACTIONS,), dtype=np.int8)

        self.step_count: int = 0
        self.has_hit_defect: int = 0
        self.first_glimpse_hit: int = 0
        self.visited_probs: List[float] = []
        self.glimpse_history: List[Tuple[int, int]] = []
        self.current_img_hr: Optional[torch.Tensor] = None

    def _select_sample_index(self, options: Optional[Dict[str, Any]]) -> int:
        if options is not None and "index" in options:
            idx = int(options["index"])
            if not (0 <= idx < self.num_samples):
                raise IndexError(f"Sample index {idx} out of range [0, {self.num_samples})")
            return idx

        if self.balanced_sampling and len(self.defect_indices) > 0 and len(self.normal_indices) > 0:
            if float(self.np_random.random()) < self.defect_sample_prob:
                return int(self.np_random.choice(self.defect_indices))
            return int(self.np_random.choice(self.normal_indices))

        return int(self.np_random.integers(0, self.num_samples))

    def _get_obs(self) -> Dict[str, np.ndarray]:
        combined_spatial = np.concatenate([self.memory_grid, self.f_global_map], axis=0).astype(
            np.float32
        )
        if self.visited_probs:
            max_p = float(max(self.visited_probs))
            mean_p = float(sum(self.visited_probs) / len(self.visited_probs))
        else:
            max_p = 0.0
            mean_p = 0.0

        budget_state = np.array(
            [
                float(self.max_glimpses - self.step_count) / float(max(1, self.max_glimpses)),
                float(self.step_count) / float(NUM_PATCHES),
                max_p,
                mean_p,
            ],
            dtype=np.float32,
        )
        return {
            "combined_spatial_grid": combined_spatial,
            "global_feat": self.global_feat.copy(),
            "budget_state": budget_state,
            "action_mask": self.action_mask.copy(),
        }

    def _get_info(self, pred_label: Optional[int] = None) -> Dict[str, Any]:
        return {
            "sample_index": self.current_idx,
            "sample_id": self.data["sample_ids"][self.current_idx],
            "y_img": self.current_y_img,
            "y_grid": self.current_y_grid.copy(),
            "glimpses": self.step_count,
            "has_hit_defect": self.has_hit_defect,
            "first_glimpse_hit": self.first_glimpse_hit,
            "glimpse_history": list(self.glimpse_history),
            "pred_label": pred_label,
            "action_mask": self.action_mask.astype(bool),
        }

    def reset(
        self,
        *,
        seed: Optional[int] = None,
        options: Optional[Dict[str, Any]] = None,
    ) -> Tuple[Dict[str, np.ndarray], Dict[str, Any]]:
        super().reset(seed=seed)
        self.current_idx = self._select_sample_index(options)
        self.current_y_img = int(self.data["y_img"][self.current_idx].item())
        self.current_y_grid = self.data["y_grid"][self.current_idx].cpu().numpy().astype(np.float32)

        self.memory_grid.fill(0.0)
        self.step_count = 0
        self.has_hit_defect = 0
        self.first_glimpse_hit = 0
        self.visited_probs = []
        self.glimpse_history = []
        self.action_mask = np.ones((NUM_ACTIONS,), dtype=np.int8)
        if self.max_glimpses <= 0:
            self.action_mask[:NUM_PATCHES] = 0

        if self.mode == "cached":
            self.current_img_hr = None
            g = self.data["g"][self.current_idx].cpu().numpy()
            p_global = self.data["p_global"][self.current_idx].cpu().numpy()
            self.global_feat = np.concatenate([g, p_global], axis=0).astype(np.float32)
            if self.use_global_spatial_map:
                self.f_global_map = (
                    self.data["f_global_map"][self.current_idx].cpu().numpy().astype(np.float32)
                )
            else:
                self.f_global_map.fill(0.0)
        else:
            self.current_img_hr = self.data["img_hr"][self.current_idx]
            if self.run_global_cnn:
                assert self.global_cnn is not None
                img_global = make_global_view(self.current_img_hr).unsqueeze(0).to(self.device)
                with torch.no_grad():
                    g_out = self.global_cnn(img_global)
                g = g_out["g"].squeeze(0).cpu().numpy()
                p_global = g_out["p_global"].squeeze(0).cpu().numpy()
                self.global_feat = np.concatenate([g, p_global], axis=0).astype(np.float32)
                if self.use_global_spatial_map:
                    self.f_global_map = g_out["f_global_map"].squeeze(0).cpu().numpy().astype(np.float32)
                else:
                    self.f_global_map.fill(0.0)
            else:
                self.global_feat.fill(0.0)
                self.f_global_map.fill(0.0)

        return self._get_obs(), self._get_info()

    def _inspect_patch(self, row: int, col: int) -> Tuple[float, np.ndarray]:
        if self.mode == "cached":
            p_rc = float(self.data["p_grid"][self.current_idx, row, col].item())
            z_rc = self.data["z_grid"][self.current_idx, row, col].cpu().numpy().astype(np.float32)
            return p_rc, z_rc

        assert self.patch_cnn is not None and self.current_img_hr is not None
        crop = extract_patch(self.current_img_hr, row, col).unsqueeze(0).to(self.device)
        with torch.no_grad():
            p_out = self.patch_cnn(crop)
        p_rc = float(p_out["prob"].item())
        z_rc = p_out["z"].squeeze(0).cpu().numpy().astype(np.float32)
        return p_rc, z_rc

    def step(
        self, action: int
    ) -> Tuple[Dict[str, np.ndarray], float, bool, bool, Dict[str, Any]]:
        action = int(action)
        if not (0 <= action < NUM_ACTIONS):
            raise ValueError(f"Action {action} out of bounds [0, {NUM_ACTIONS - 1}]")
        if self.action_mask[action] == 0:
            raise ValueError(f"Attempted masked invalid action {action} at step {self.step_count}")

        if action < NUM_PATCHES:
            row, col = divmod(action, GRID_COLS)
            p_rc, z_rc = self._inspect_patch(row, col)

            # Update 35-channel spatial memory at (row, col)
            self.memory_grid[0, row, col] = 1.0
            self.memory_grid[1, row, col] = p_rc
            self.memory_grid[2, row, col] = float(row) / float(GRID_ROWS - 1)
            self.memory_grid[3, row, col] = float(col) / float(GRID_COLS - 1)
            self.memory_grid[4:35, row, col] = z_rc

            self.visited_probs.append(p_rc)
            self.glimpse_history.append((row, col))

            is_defect_patch = bool(self.current_y_grid[row, col] >= 0.5)
            is_first_hit = is_defect_patch and (self.has_hit_defect == 0)
            if self.step_count == 0 and is_defect_patch:
                self.first_glimpse_hit = 1
            if is_defect_patch:
                self.has_hit_defect = 1

            reward = -self.lambda_cost + (self.beta_shaping if is_first_hit else 0.0)
            self.step_count += 1

            # Update action mask: prevent revisiting and force terminal decision at budget limit
            self.action_mask[action] = 0
            if self.step_count >= self.max_glimpses:
                self.action_mask[:NUM_PATCHES] = 0

            return self._get_obs(), float(reward), False, False, self._get_info(pred_label=None)

        # Terminal action: DECLARE_GOOD (32) or DECLARE_DEFECT (33)
        pred = 0 if action == ACTION_DECLARE_GOOD else 1
        y_true = self.current_y_img
        if y_true == 0 and pred == 0:
            reward = self.tn_reward
        elif y_true == 1 and pred == 1:
            reward = self.tp_reward
        elif y_true == 0 and pred == 1:
            reward = self.fp_reward
        else:
            reward = self.fn_reward

        return self._get_obs(), float(reward), True, False, self._get_info(pred_label=pred)
