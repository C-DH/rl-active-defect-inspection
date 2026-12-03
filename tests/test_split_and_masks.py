"""Unit tests for data split leakage, Y_grid fallback, and Cache vs On-Demand consistency."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
from PIL import Image
import pytest
import torch
import yaml

from scripts.run_all_experiments import build_pipeline_commands, parse_args as parse_runner_args
from src.dataset import (
    _scan_ksdd2_folder,
    compute_patch_grid_labels,
    extract_feature_cache,
    generate_synthetic_ksdd2_tensors,
    prepare_and_save_splits,
    preprocess_pil_pair,
)
from src.env import ACTION_DECLARE_GOOD, DefectInspectionEnv
from src.models import GlobalCNN, PatchCNN


def test_stratified_split_zero_leakage(tmp_path: Path) -> None:
    meta = prepare_and_save_splits(
        raw_dir=tmp_path / "raw",
        processed_dir=tmp_path / "processed",
        val_ratio=0.15,
        split_seed=42,
        use_synthetic_smoke=True,
        synthetic_train_total=60,
        synthetic_test_total=30,
        synthetic_defect_ratio=0.20,
    )
    train_ids = set(meta["train_ids"])
    val_ids = set(meta["val_ids"])
    test_ids = set(meta["test_ids"])

    assert len(train_ids) + len(val_ids) == 60
    assert len(test_ids) == 30
    assert train_ids.isdisjoint(val_ids)
    assert train_ids.isdisjoint(test_ids)
    assert val_ids.isdisjoint(test_ids)


def test_patch_grid_consistency_fallback() -> None:
    # Case 1: Defective image with only 4 defect pixels (< threshold 16) in cell (5, 2)
    mask_small = torch.zeros((512, 256), dtype=torch.uint8)
    mask_small[5 * 64 + 10 : 5 * 64 + 12, 2 * 64 + 10 : 2 * 64 + 12] = 1
    y_grid = compute_patch_grid_labels(mask_small, y_img=1, threshold=16)
    assert int(y_grid.sum().item()) == 1
    assert y_grid[5, 2].item() == 1.0

    # Case 2: Defective pixels lost during resize (all zeros in mask_hr), centroid fallback
    mask_empty = torch.zeros((512, 256), dtype=torch.uint8)
    y_grid_cent = compute_patch_grid_labels(
        mask_empty,
        y_img=1,
        orig_mask_centroid_norm=(0.80, 0.60),
        threshold=16,
    )
    assert int(y_grid_cent.sum().item()) == 1
    assert y_grid_cent[6, 2].item() == 1.0

    # Case 3: Normal image always zero
    y_grid_norm = compute_patch_grid_labels(mask_small, y_img=0, threshold=16)
    assert int(y_grid_norm.sum().item()) == 0

    # Case 4: Full PIL preprocessing preserves Y_grid.sum() >= 1 on tiny mask
    raw_img = Image.fromarray(np.full((630, 230, 3), 128, dtype=np.uint8))
    raw_mask_arr = np.zeros((630, 230), dtype=np.uint8)
    raw_mask_arr[315, 115] = 255
    raw_mask = Image.fromarray(raw_mask_arr)
    sample = preprocess_pil_pair(raw_img, raw_mask)
    assert sample["y_img"] == 1
    assert int(sample["y_grid"].sum().item()) >= 1


def test_cache_vs_on_demand_numerical_consistency() -> None:
    torch.manual_seed(42)
    _, test_list = generate_synthetic_ksdd2_tensors(
        num_train_total=10,
        num_test_total=6,
        defect_ratio=0.5,
        seed=42,
    )
    split_data = {
        "sample_ids": [s["sample_id"] for s in test_list],
        "img_hr": torch.stack([s["img_hr"] for s in test_list], dim=0),
        "mask_hr": torch.stack([s["mask_hr"] for s in test_list], dim=0),
        "img_global": torch.stack([s["img_global"] for s in test_list], dim=0),
        "y_grid": torch.stack([s["y_grid"] for s in test_list], dim=0),
        "y_img": torch.tensor([s["y_img"] for s in test_list], dtype=torch.int64),
    }

    device = torch.device("cpu")
    global_cnn = GlobalCNN().to(device).eval()
    patch_cnn = PatchCNN().to(device).eval()
    cache = extract_feature_cache(split_data, global_cnn, patch_cnn, device=device, flip_modes=("none",))

    env_cached = DefectInspectionEnv(
        data_source=cache,
        mode="cached",
        balanced_sampling=False,
        max_glimpses=8,
    )
    env_ondemand = DefectInspectionEnv(
        data_source=split_data,
        mode="on_demand",
        global_cnn=global_cnn,
        patch_cnn=patch_cnn,
        device=device,
        balanced_sampling=False,
        max_glimpses=8,
    )

    actions = [0, 7, 15, 24, 31]
    for idx in range(len(test_list)):
        obs_c, _ = env_cached.reset(options={"index": idx})
        obs_o, _ = env_ondemand.reset(options={"index": idx})
        for key in ("combined_spatial_grid", "global_feat", "budget_state", "action_mask"):
            diff = float(np.max(np.abs(obs_c[key] - obs_o[key])))
            assert diff < 1e-5, f"Reset mismatch for {key}: {diff}"

        for a in actions:
            obs_c, rew_c, term_c, _, _ = env_cached.step(a)
            obs_o, rew_o, term_o, _, _ = env_ondemand.step(a)
            assert abs(rew_c - rew_o) < 1e-6
            assert term_c == term_o
            for key in ("combined_spatial_grid", "global_feat", "budget_state", "action_mask"):
                diff = float(np.max(np.abs(obs_c[key] - obs_o[key])))
                assert diff < 1e-5, f"Step mismatch at action {a} for {key}: {diff}"

        _, rew_c, term_c, _, _ = env_cached.step(ACTION_DECLARE_GOOD)
        _, rew_o, term_o, _, _ = env_ondemand.step(ACTION_DECLARE_GOOD)
        assert abs(rew_c - rew_o) < 1e-6
        assert term_c and term_o


def test_scan_ksdd2_ignores_stray_copy_files_and_validates_gt(tmp_path: Path) -> None:
    folder = tmp_path / "train"
    folder.mkdir()
    dummy_img = Image.fromarray(np.full((64, 32, 3), 120, dtype=np.uint8))
    dummy_gt = Image.fromarray(np.zeros((64, 32), dtype=np.uint8))

    # Valid canonical pairs
    dummy_img.save(folder / "10000.png")
    dummy_gt.save(folder / "10000_GT.png")
    dummy_img.save(folder / "10301.png")
    dummy_gt.save(folder / "10301_GT.png")

    # Stray copy files found in raw KolektorSDD2.zip
    dummy_img.save(folder / "10301 (copy).png")
    dummy_gt.save(folder / "10301_GT (copy).png")

    pairs = _scan_ksdd2_folder(folder)
    sample_ids = [img_p.stem for img_p, _ in pairs]
    assert sample_ids == ["10000", "10301"]

    # Missing GT mask for a canonical numeric image must raise FileNotFoundError
    dummy_img.save(folder / "10999.png")
    with pytest.raises(FileNotFoundError):
        _scan_ksdd2_folder(folder)


def test_prepare_splits_requires_raw_data_unless_synthetic_flag_set(tmp_path: Path) -> None:
    with pytest.raises(FileNotFoundError):
        prepare_and_save_splits(
            raw_dir=tmp_path / "missing_raw",
            processed_dir=tmp_path / "processed",
            use_synthetic_smoke=False,
        )


def test_preserve_val_ids_reproduces_exact_val_split(tmp_path: Path) -> None:
    raw_ksdd2 = tmp_path / "raw" / "KolektorSDD2"
    (raw_ksdd2 / "train").mkdir(parents=True)
    (raw_ksdd2 / "test").mkdir(parents=True)

    dummy_img = Image.fromarray(np.full((64, 32, 3), 100, dtype=np.uint8))
    normal_gt = Image.fromarray(np.zeros((64, 32), dtype=np.uint8))
    defect_gt_arr = np.zeros((64, 32), dtype=np.uint8)
    defect_gt_arr[10:25, 10:20] = 255
    defect_gt = Image.fromarray(defect_gt_arr)

    for idx in range(10000, 10012):
        dummy_img.save(raw_ksdd2 / "train" / f"{idx}.png")
        (defect_gt if idx % 4 == 0 else normal_gt).save(raw_ksdd2 / "train" / f"{idx}_GT.png")
    for idx in range(20000, 20004):
        dummy_img.save(raw_ksdd2 / "test" / f"{idx}.png")
        (defect_gt if idx == 20000 else normal_gt).save(raw_ksdd2 / "test" / f"{idx}_GT.png")

    expected_val = ["ksdd2_train_10008", "ksdd2_train_10001", "ksdd2_train_10005"]
    val_json = tmp_path / "val_ids.json"
    val_json.write_text(json.dumps({"val_ids": expected_val}), encoding="utf-8")

    meta = prepare_and_save_splits(
        raw_dir=tmp_path / "raw",
        processed_dir=tmp_path / "processed",
        use_synthetic_smoke=False,
        preserve_val_ids_from=val_json,
    )
    assert meta["val_ids"] == sorted(expected_val)
    assert set(meta["train_ids"]).isdisjoint(set(meta["val_ids"]))
    assert len(meta["train_ids"]) == 9
    assert len(meta["test_ids"]) == 4


def test_smoke_config_isolates_all_output_paths() -> None:
    smoke_cfg = yaml.safe_load(Path("configs/smoke.yaml").read_text(encoding="utf-8"))
    assert smoke_cfg["data"]["processed_dir"] != "data/processed"
    assert smoke_cfg["paths"]["checkpoints_dir"] != "results/checkpoints"
    assert smoke_cfg["paths"]["logs_dir"] != "results/logs"
    assert smoke_cfg["paths"]["figures_dir"] != "results/figures"
    assert Path("configs/ksdd2_val_ids.json").exists()
    val_payload = json.loads(Path("configs/ksdd2_val_ids.json").read_text(encoding="utf-8"))
    assert len(val_payload["val_ids"]) == 350
    assert len(set(val_payload["val_ids"])) == 350


@pytest.mark.parametrize(
    "cli_args",
    [
        ["--smoke"],
        ["--use_synthetic_smoke"],
        ["--smoke", "--config", "./configs/default.yaml"],
        ["--config", "configs/smoke.yaml"],
    ],
)
def test_runner_smoke_variants_fully_isolate_all_child_commands(cli_args: list[str]) -> None:
    args = parse_runner_args(cli_args)
    cfg_path, is_smoke, commands = build_pipeline_commands(args, py="python")
    assert is_smoke is True
    assert len(commands) > 5

    eff_cfg = yaml.safe_load(Path(cfg_path).read_text(encoding="utf-8"))
    assert eff_cfg["data"]["processed_dir"] != "data/processed"
    assert eff_cfg["paths"]["checkpoints_dir"] != "results/checkpoints"
    assert eff_cfg["paths"]["logs_dir"] != "results/logs"
    assert eff_cfg["paths"]["figures_dir"] != "results/figures"

    # Every child command must share the exact same isolated smoke config and never attach real Val IDs
    for cmd in commands:
        cfg_idx = cmd.index("--config")
        assert cmd[cfg_idx + 1] == cfg_path
        assert "--preserve_val_ids" not in cmd
        assert "ksdd2_val_ids.json" not in " ".join(cmd)


def test_runner_production_mode_preserves_tracked_val_ids() -> None:
    args = parse_runner_args([])
    cfg_path, is_smoke, commands = build_pipeline_commands(args, py="python")
    assert is_smoke is False
    assert cfg_path == "configs/default.yaml"
    prep_cmd = commands[0]
    assert "prepare_data.py" in prep_cmd[1]
    assert "--preserve_val_ids" in prep_cmd
    assert "configs/ksdd2_val_ids.json" in prep_cmd
