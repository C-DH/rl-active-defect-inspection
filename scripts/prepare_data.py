"""Prepare KolektorSDD2 or synthetic smoke splits with zero data leakage."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

import yaml

ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from src.dataset import prepare_and_save_splits


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Prepare train/val/test splits for Active Defect Inspection RL.")
    parser.add_argument("--config", type=str, default="configs/default.yaml")
    parser.add_argument("--raw_dir", type=str, default=None)
    parser.add_argument("--processed_dir", type=str, default=None)
    parser.add_argument("--use_synthetic_smoke", action="store_true")
    parser.add_argument("--preserve_val_ids", type=str, default=None, help="Path to split_metadata.json whose val_ids to preserve.")
    parser.add_argument("--synthetic_train_total", type=int, default=None)
    parser.add_argument("--synthetic_test_total", type=int, default=None)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    with open(args.config, "r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)

    data_cfg = cfg["data"]
    raw_dir = args.raw_dir or data_cfg["raw_dir"]
    use_smoke = bool(args.use_synthetic_smoke or data_cfg.get("use_synthetic_smoke", False))
    if args.processed_dir:
        processed_dir = args.processed_dir
    elif use_smoke and str(data_cfg["processed_dir"]) == "data/processed":
        processed_dir = "data/processed_smoke"
        print(f"[Smoke Guard] Redirecting synthetic smoke output to isolated dir: {processed_dir}")
    else:
        processed_dir = data_cfg["processed_dir"]

    meta = prepare_and_save_splits(
        raw_dir=raw_dir,
        processed_dir=processed_dir,
        val_ratio=float(data_cfg["val_ratio"]),
        split_seed=int(data_cfg["split_seed"]),
        use_synthetic_smoke=use_smoke,
        synthetic_train_total=int(args.synthetic_train_total or data_cfg.get("synthetic_train_total", 240)),
        synthetic_test_total=int(args.synthetic_test_total or data_cfg.get("synthetic_test_total", 120)),
        synthetic_defect_ratio=float(data_cfg.get("synthetic_defect_ratio", 0.20)),
        preserve_val_ids_from=args.preserve_val_ids,
    )
    print(f"Data preparation complete ({meta['source_mode']}):")
    print(json.dumps(meta["counts"], indent=2))


if __name__ == "__main__":
    main()
