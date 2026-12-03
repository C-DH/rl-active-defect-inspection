"""Unit tests for DefectInspectionEnv: Gymnasium API, Action Masking, and First-Hit Reward."""

from __future__ import annotations

from pathlib import Path

from gymnasium.utils.env_checker import check_env
import numpy as np
import pytest
import torch

from scripts.evaluate import build_rl_group_key, validate_unique_rl_checkpoint_seeds
from src.env import ACTION_DECLARE_DEFECT, ACTION_DECLARE_GOOD, DefectInspectionEnv
from src.models import PatchCNN


def _make_dummy_cached_data() -> dict:
    # Sample 0: defective at (0, 1) and (2, 3) -> actions 1 and 11
    # Sample 1: normal (no defect patches)
    y_grid = torch.zeros((2, 8, 4), dtype=torch.float32)
    y_grid[0, 0, 1] = 1.0
    y_grid[0, 2, 3] = 1.0
    return {
        "sample_ids": ["def_0", "norm_1"],
        "g": torch.randn((2, 64), dtype=torch.float32),
        "p_global": torch.tensor([[0.8], [0.1]], dtype=torch.float32),
        "f_global_map": torch.ones((2, 16, 8, 4), dtype=torch.float32) * 0.25,
        "z_grid": torch.randn((2, 8, 4, 31), dtype=torch.float32),
        "p_grid": torch.rand((2, 8, 4), dtype=torch.float32),
        "y_grid": y_grid,
        "y_img": torch.tensor([1, 0], dtype=torch.int64),
    }


def test_gymnasium_check_env() -> None:
    env = DefectInspectionEnv(
        data_source=_make_dummy_cached_data(),
        mode="cached",
        max_glimpses=4,
    )
    check_env(env, skip_render_check=True)


def test_action_masking_and_budget_termination() -> None:
    env = DefectInspectionEnv(
        data_source=_make_dummy_cached_data(),
        mode="cached",
        max_glimpses=3,
    )
    obs, _ = env.reset(options={"index": 0})
    assert obs["action_mask"].sum() == 34

    # Step 1: visit patch 5
    obs, _, term, _, _ = env.step(5)
    assert not term
    assert obs["action_mask"][5] == 0
    with pytest.raises(ValueError):
        env.step(5)

    # Step 2 and 3: reach max_glimpses=3 -> only DECLARE_GOOD(32) & DECLARE_DEFECT(33) remain open
    env.step(6)
    obs, _, term, _, _ = env.step(7)
    assert not term
    assert np.all(obs["action_mask"][:32] == 0)
    assert obs["action_mask"][ACTION_DECLARE_GOOD] == 1
    assert obs["action_mask"][ACTION_DECLARE_DEFECT] == 1

    _, reward, term, _, info = env.step(ACTION_DECLARE_DEFECT)
    assert term
    assert reward == pytest.approx(1.2)
    assert info["pred_label"] == 1


def test_first_hit_only_reward_and_terminal_matrix() -> None:
    data = _make_dummy_cached_data()
    env = DefectInspectionEnv(
        data_source=data,
        mode="cached",
        max_glimpses=8,
        lambda_cost=0.03,
        beta_shaping=0.20,
        tp_reward=1.2,
        tn_reward=1.0,
        fp_reward=-1.0,
        fn_reward=-1.2,
    )
    # Defective image (index 0): defect patches at action 1 and action 11
    env.reset(options={"index": 0})
    # Clean patch (action 0) -> -0.03
    _, r0, _, _, _ = env.step(0)
    assert r0 == pytest.approx(-0.03)
    # First defect hit (action 1) -> -0.03 + 0.20 = +0.17
    _, r1, _, _, info1 = env.step(1)
    assert r1 == pytest.approx(0.17)
    assert info1["has_hit_defect"] == 1
    # Second defect hit (action 11) -> NO second beta bonus! Only -0.03
    _, r2, _, _, _ = env.step(11)
    assert r2 == pytest.approx(-0.03)
    # False Negative terminal reward -> -1.2
    _, r_fn, term, _, _ = env.step(ACTION_DECLARE_GOOD)
    assert term and r_fn == pytest.approx(-1.2)

    # Normal image (index 1): TN = +1.0, FP = -1.0
    env.reset(options={"index": 1})
    _, r_tn, term, _, _ = env.step(ACTION_DECLARE_GOOD)
    assert term and r_tn == pytest.approx(1.0)

    env.reset(options={"index": 1})
    _, r_fp, term, _, _ = env.step(ACTION_DECLARE_DEFECT)
    assert term and r_fp == pytest.approx(-1.0)


def test_global_spatial_map_ablation_zero_mask() -> None:
    data = _make_dummy_cached_data()
    env = DefectInspectionEnv(
        data_source=data,
        mode="cached",
        use_global_spatial_map=False,
    )
    obs, _ = env.reset(options={"index": 0})
    assert obs["combined_spatial_grid"].shape == (51, 8, 4)
    assert np.all(obs["combined_spatial_grid"][35:51] == 0.0)


def test_on_demand_skips_global_cnn_when_disabled() -> None:
    class ExplodingGlobalCNN(torch.nn.Module):
        def forward(self, x: torch.Tensor):
            raise AssertionError("GlobalCNN should not be called when run_global_cnn=False")

    split_data = {
        "sample_ids": ["sample_0"],
        "img_hr": torch.zeros((1, 3, 512, 256), dtype=torch.float32),
        "img_global": torch.zeros((1, 3, 128, 64), dtype=torch.float32),
        "y_grid": torch.zeros((1, 8, 4), dtype=torch.float32),
        "y_img": torch.tensor([0], dtype=torch.int64),
    }
    env = DefectInspectionEnv(
        data_source=split_data,
        mode="on_demand",
        global_cnn=ExplodingGlobalCNN(),
        patch_cnn=PatchCNN().eval(),
        device=torch.device("cpu"),
        run_global_cnn=False,
    )
    obs, _ = env.reset(options={"index": 0})
    assert np.all(obs["global_feat"] == 0.0)
    assert np.all(obs["combined_spatial_grid"][35:51] == 0.0)


def test_evaluate_group_key_separates_v1_and_tuned() -> None:
    v1_payload = {
        "algo": "ddqn",
        "lambda_cost": 0.05,
        "reward_mode": "shaped",
        "use_global_spatial_map": True,
        "variant": "v1",
        "defect_sample_prob": 0.35,
        "fp_reward": -1.0,
    }
    tuned_payload = {
        "algo": "ddqn",
        "lambda_cost": 0.05,
        "reward_mode": "shaped",
        "use_global_spatial_map": True,
        "variant": "tuned",
        "defect_sample_prob": 0.22,
        "fp_reward": -1.5,
    }
    legacy_tuned_payload = {
        "algo": "ddqn",
        "lambda_cost": 0.05,
        "reward_mode": "shaped",
        "use_global_spatial_map": True,
    }

    g_v1, v_v1 = build_rl_group_key(v1_payload, Path("ddqn_lam0.05_shaped_map1_seed42.pt"))
    g_tuned, v_tuned = build_rl_group_key(tuned_payload, Path("ddqn_tuned_lam0p05_seed42.pt"))
    g_legacy, v_legacy = build_rl_group_key(legacy_tuned_payload, Path("ddqn_tuned_lam0p05_seed42.pt"))

    assert v_v1 == "v1"
    assert v_tuned == "tuned"
    assert v_legacy == "tuned"
    assert g_v1 != g_tuned
    assert g_tuned == g_legacy


def test_validate_unique_rl_checkpoint_seeds_rejects_duplicates(tmp_path: Path) -> None:
    ckpt_a = tmp_path / "ddqn_tuned_a_seed42_best.pt"
    ckpt_b = tmp_path / "ddqn_tuned_b_seed42_best.pt"
    ckpt_v1 = tmp_path / "ddqn_lam0p05_seed42_best.pt"

    tuned_payload = {
        "algo": "ddqn",
        "seed": 42,
        "lambda_cost": 0.05,
        "reward_mode": "shaped",
        "use_global_spatial_map": True,
        "variant": "tuned",
        "defect_sample_prob": 0.22,
        "fp_reward": -1.5,
    }
    v1_payload = {
        "algo": "ddqn",
        "seed": 42,
        "lambda_cost": 0.05,
        "reward_mode": "shaped",
        "use_global_spatial_map": True,
        "variant": "v1",
        "defect_sample_prob": 0.35,
        "fp_reward": -1.0,
    }
    torch.save(tuned_payload, ckpt_a)
    torch.save(tuned_payload, ckpt_b)
    torch.save(v1_payload, ckpt_v1)

    # Distinct regimes with the same seed are valid
    loaded = validate_unique_rl_checkpoint_seeds([ckpt_a, ckpt_v1], map_location="cpu")
    assert len(loaded) == 2

    # Same regime with duplicate seed must fail BEFORE any CSV is written
    with pytest.raises(ValueError, match="Duplicate seed 42"):
        validate_unique_rl_checkpoint_seeds([ckpt_a, ckpt_b], map_location="cpu")
