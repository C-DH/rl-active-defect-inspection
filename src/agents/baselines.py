"""Heuristic and non-RL baselines plus validation-split threshold tuning."""

from __future__ import annotations

from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
from sklearn.metrics import f1_score
import torch
import torch.nn.functional as F

from src.dataset import GRID_COLS, GRID_ROWS, make_global_view
from src.env import ACTION_DECLARE_DEFECT, ACTION_DECLARE_GOOD, DefectInspectionEnv, NUM_PATCHES


def tune_thresholds_on_val(
    val_cache: Dict[str, Any],
    grid_points: int = 99,
) -> Dict[str, float]:
    """Grid-search tau_global and tau_patch maximizing Macro F1 on the validation split."""
    y_true = val_cache["y_img"].cpu().numpy().astype(np.int64)
    p_global = val_cache["p_global"].squeeze(-1).cpu().numpy()
    p_grid_max = val_cache["p_grid"].amax(dim=(1, 2)).cpu().numpy()

    candidates = np.linspace(0.05, 0.95, grid_points)

    best_tau_global = 0.5
    best_f1_global = -1.0
    for tau in candidates:
        preds = (p_global >= tau).astype(np.int64)
        score = float(f1_score(y_true, preds, average="macro", zero_division=0))
        if score > best_f1_global:
            best_f1_global = score
            best_tau_global = float(tau)

    best_tau_patch = 0.5
    best_f1_patch = -1.0
    for tau in candidates:
        preds = (p_grid_max >= tau).astype(np.int64)
        score = float(f1_score(y_true, preds, average="macro", zero_division=0))
        if score > best_f1_patch:
            best_f1_patch = score
            best_tau_patch = float(tau)

    return {
        "tau_global": best_tau_global,
        "val_macro_f1_global": best_f1_global,
        "tau_patch": best_tau_patch,
        "val_macro_f1_patch": best_f1_patch,
    }


def compute_global_saliency_order(img_global: torch.Tensor) -> List[int]:
    """Rank the 32 grid cells (8x4) descending by Laplacian energy + pixel variance on 64x32 view."""
    if img_global.ndim == 3:
        img = img_global.unsqueeze(0)
    else:
        img = img_global

    # Convert to grayscale (1, 1, 64, 32)
    gray = img.mean(dim=1, keepdim=True)
    lap_kernel = torch.tensor(
        [[0.0, 1.0, 0.0], [1.0, -4.0, 1.0], [0.0, 1.0, 0.0]],
        dtype=gray.dtype,
        device=gray.device,
    ).view(1, 1, 3, 3)
    lap = F.conv2d(gray, lap_kernel, padding=1).abs().squeeze(0).squeeze(0)  # (64, 32)
    gray_2d = gray.squeeze(0).squeeze(0)  # (64, 32)

    cell_h = 64 // GRID_ROWS  # 8
    cell_w = 32 // GRID_COLS  # 8
    scores: List[Tuple[float, int]] = []
    for r in range(GRID_ROWS):
        for c in range(GRID_COLS):
            y0, y1 = r * cell_h, (r + 1) * cell_h
            x0, x1 = c * cell_w, (c + 1) * cell_w
            lap_sum = float(lap[y0:y1, x0:x1].sum().item())
            var_val = float(gray_2d[y0:y1, x0:x1].var(unbiased=False).item())
            scores.append((lap_sum + var_val, r * GRID_COLS + c))

    scores.sort(key=lambda item: item[0], reverse=True)
    return [cell_idx for _, cell_idx in scores]


class BaseInspectionBaseline:
    """Base interface for evaluating heuristic baselines on DefectInspectionEnv."""

    name: str = "Base"

    def run_episode(
        self,
        env: DefectInspectionEnv,
        sample_index: int,
        rng: np.random.Generator,
        img_global_override: Optional[torch.Tensor] = None,
    ) -> Dict[str, Any]:
        raise NotImplementedError


class AlwaysGoodBaseline(BaseInspectionBaseline):
    """Predicts normal (0) with zero glimpses."""

    name = "Always-Good"

    def run_episode(
        self,
        env: DefectInspectionEnv,
        sample_index: int,
        rng: np.random.Generator,
        img_global_override: Optional[torch.Tensor] = None,
    ) -> Dict[str, Any]:
        _, info = env.reset(options={"index": sample_index})
        _, _, _, _, term_info = env.step(ACTION_DECLARE_GOOD)
        return term_info


class GlobalOnlyBaseline(BaseInspectionBaseline):
    """Predicts immediately from GlobalCNN p_global >= tau_global with zero glimpses."""

    name = "Global-Only"

    def __init__(self, tau_global: float = 0.5) -> None:
        self.tau_global = float(tau_global)

    def run_episode(
        self,
        env: DefectInspectionEnv,
        sample_index: int,
        rng: np.random.Generator,
        img_global_override: Optional[torch.Tensor] = None,
    ) -> Dict[str, Any]:
        obs, _ = env.reset(options={"index": sample_index})
        p_global = float(obs["global_feat"][-1])
        action = ACTION_DECLARE_DEFECT if p_global >= self.tau_global else ACTION_DECLARE_GOOD
        _, _, _, _, term_info = env.step(action)
        return term_info


class RandomGlimpseBaseline(BaseInspectionBaseline):
    """Randomly inspects up to K patches and declares defect immediately if p_{r,c} >= tau_patch."""

    def __init__(self, budget: int = 8, tau_patch: float = 0.5) -> None:
        self.budget = int(budget)
        self.tau_patch = float(tau_patch)
        self.name = f"Random-Glimpse (K={self.budget})"

    def run_episode(
        self,
        env: DefectInspectionEnv,
        sample_index: int,
        rng: np.random.Generator,
        img_global_override: Optional[torch.Tensor] = None,
    ) -> Dict[str, Any]:
        obs, _ = env.reset(options={"index": sample_index})
        order = rng.permutation(NUM_PATCHES).tolist()
        for cell in order[: self.budget]:
            obs, _, _, _, _ = env.step(int(cell))
            max_p = float(obs["budget_state"][2])
            if max_p >= self.tau_patch:
                _, _, _, _, term_info = env.step(ACTION_DECLARE_DEFECT)
                return term_info

        _, _, _, _, term_info = env.step(ACTION_DECLARE_GOOD)
        return term_info


class SaliencyHeuristicBaseline(BaseInspectionBaseline):
    """Inspects patches in descending global Laplacian+Variance order up to K steps."""

    def __init__(self, budget: int = 8, tau_patch: float = 0.5) -> None:
        self.budget = int(budget)
        self.tau_patch = float(tau_patch)
        self.name = f"Saliency-Heuristic (K={self.budget})"

    def run_episode(
        self,
        env: DefectInspectionEnv,
        sample_index: int,
        rng: np.random.Generator,
        img_global_override: Optional[torch.Tensor] = None,
    ) -> Dict[str, Any]:
        obs, _ = env.reset(options={"index": sample_index})
        if img_global_override is not None:
            img_global = img_global_override
        elif env.current_img_hr is not None:
            img_global = make_global_view(env.current_img_hr)
        else:
            raise ValueError("SaliencyHeuristicBaseline requires On-Demand env or img_global_override.")

        order = compute_global_saliency_order(img_global)
        for cell in order[: self.budget]:
            obs, _, _, _, _ = env.step(int(cell))
            max_p = float(obs["budget_state"][2])
            if max_p >= self.tau_patch:
                _, _, _, _, term_info = env.step(ACTION_DECLARE_DEFECT)
                return term_info

        _, _, _, _, term_info = env.step(ACTION_DECLARE_GOOD)
        return term_info


class FullScanBaseline(BaseInspectionBaseline):
    """Exhaustive 32-patch Full-Scan baseline declaring defect if max p_{r,c} >= tau_patch."""

    name = "FullScanBaseline (K=32)"

    def __init__(self, tau_patch: float = 0.5) -> None:
        self.tau_patch = float(tau_patch)

    def run_episode(
        self,
        env: DefectInspectionEnv,
        sample_index: int,
        rng: np.random.Generator,
        img_global_override: Optional[torch.Tensor] = None,
    ) -> Dict[str, Any]:
        obs, _ = env.reset(options={"index": sample_index})
        for cell in range(NUM_PATCHES):
            obs, _, _, _, _ = env.step(cell)
        max_p = float(obs["budget_state"][2])
        action = ACTION_DECLARE_DEFECT if max_p >= self.tau_patch else ACTION_DECLARE_GOOD
        _, _, _, _, term_info = env.step(action)
        return term_info
