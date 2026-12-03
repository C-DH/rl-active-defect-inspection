"""Cross-platform experiment runner (legacy v1 70-run sweep and isolated --smoke validation)."""

from __future__ import annotations

import argparse
import os
from pathlib import Path
import subprocess
import sys
from typing import List, Tuple

import yaml

ROOT_DIR = Path(__file__).resolve().parent.parent
PROD_PATHS = {
    "data/processed",
    "results/checkpoints",
    "results/logs",
    "results/figures",
}


def _run(cmd: list[str]) -> None:
    print(">>", " ".join(cmd), flush=True)
    env = dict(os.environ)
    env["OMP_NUM_THREADS"] = "1"
    env["MKL_NUM_THREADS"] = "1"
    env["OPENBLAS_NUM_THREADS"] = "1"
    subprocess.run(cmd, cwd=str(ROOT_DIR), env=env, check=True)


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run Stage 1 + Stage 2 (Exp 1~3) + Evaluate + Plots.")
    parser.add_argument("--config", type=str, default="configs/default.yaml")
    parser.add_argument("--smoke", action="store_true", help="Run fast end-to-end smoke suite on synthetic data.")
    parser.add_argument("--use_synthetic_smoke", action="store_true")
    parser.add_argument("--skip_stage1", action="store_true", help="Skip data prep and Stage 1 encoder training.")
    parser.add_argument("--device", type=str, default=None)
    return parser.parse_args(argv)


def _uses_production_paths(cfg: dict) -> bool:
    candidates = [
        str(cfg.get("data", {}).get("processed_dir", "")).replace("\\", "/").strip("./"),
        str(cfg.get("paths", {}).get("checkpoints_dir", "")).replace("\\", "/").strip("./"),
        str(cfg.get("paths", {}).get("logs_dir", "")).replace("\\", "/").strip("./"),
        str(cfg.get("paths", {}).get("figures_dir", "")).replace("\\", "/").strip("./"),
    ]
    return any(c in PROD_PATHS for c in candidates)


def build_pipeline_commands(
    args: argparse.Namespace,
    py: str = sys.executable,
) -> Tuple[str, bool, List[List[str]]]:
    """Resolve smoke/real mode once and build consistent child commands with isolated smoke paths."""
    raw_cfg_path = Path(args.config)
    resolved_cfg_path = raw_cfg_path if raw_cfg_path.is_absolute() else (ROOT_DIR / raw_cfg_path).resolve()
    with open(resolved_cfg_path, "r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)

    is_smoke = bool(
        args.smoke or args.use_synthetic_smoke or cfg.get("data", {}).get("use_synthetic_smoke", False)
    )
    config_path = args.config
    if is_smoke and _uses_production_paths(cfg):
        smoke_yaml = ROOT_DIR / "configs" / "smoke.yaml"
        if not smoke_yaml.exists():
            raise FileNotFoundError(f"Isolated smoke config not found: {smoke_yaml}")
        config_path = "configs/smoke.yaml"

    dev_args = ["--device", args.device] if args.device else []
    commands: List[List[str]] = []

    if is_smoke:
        seeds = [42, 43]
        stage1_epochs: int | None = 5
        rl_episodes: int | None = 200
        eval_interval: int | None = 100
        lambdas_extra = [0.0, 0.10]
        warmup_iters: int | None = 5
        prep_cmd = [py, "scripts/prepare_data.py", "--config", config_path, "--use_synthetic_smoke"]
    else:
        seeds = [42, 43, 44, 45, 46]
        stage1_epochs = None
        rl_episodes = None
        eval_interval = None
        lambdas_extra = [0.0, 0.02, 0.05, 0.10]
        warmup_iters = None
        prep_cmd = [py, "scripts/prepare_data.py", "--config", config_path]
        val_ids_file = ROOT_DIR / "configs" / "ksdd2_val_ids.json"
        if val_ids_file.exists():
            prep_cmd.extend(["--preserve_val_ids", "configs/ksdd2_val_ids.json"])

    if not args.skip_stage1:
        commands.append(prep_cmd)
        enc_cmd = [py, "scripts/train_encoder.py", "--config", config_path, *dev_args]
        if stage1_epochs is not None:
            enc_cmd.extend(["--epochs", str(stage1_epochs), "--no_train_flips"])
        commands.append(enc_cmd)

    def _make_rl_cmd(algo: str, lam: float, reward_mode: str, seed: int, no_map: bool = False) -> List[str]:
        cmd = [
            py,
            "scripts/train_rl.py",
            "--config",
            config_path,
            "--algo",
            algo,
            "--lambda_cost",
            str(lam),
            "--reward_mode",
            reward_mode,
            "--seed",
            str(seed),
            *dev_args,
        ]
        if no_map:
            cmd.append("--no_global_spatial_map")
        if rl_episodes is not None:
            cmd.extend(["--episodes", str(rl_episodes)])
        if eval_interval is not None:
            cmd.extend(["--eval_interval", str(eval_interval)])
        return cmd

    for algo in ("ddqn", "ppo"):
        for s in seeds:
            commands.append(_make_rl_cmd(algo, 0.03, "shaped", s, no_map=False))

    for algo in ("ddqn", "ppo"):
        for lam in lambdas_extra:
            for s in seeds:
                commands.append(_make_rl_cmd(algo, lam, "shaped", s, no_map=False))

    for algo in ("ddqn", "ppo"):
        for s in seeds:
            commands.append(_make_rl_cmd(algo, 0.03, "sparse", s, no_map=False))
            commands.append(_make_rl_cmd(algo, 0.03, "shaped", s, no_map=True))

    eval_cmd = [py, "scripts/evaluate.py", "--config", config_path, *dev_args]
    if warmup_iters is not None:
        eval_cmd.extend(["--warmup_iters", str(warmup_iters)])
    commands.append(eval_cmd)

    commands.append([py, "scripts/generate_plots.py", "--config", config_path])
    return config_path, is_smoke, commands


def main() -> None:
    args = parse_args()
    config_path, is_smoke, commands = build_pipeline_commands(args, py=sys.executable)
    if is_smoke:
        print(f"[Smoke Guard] Running isolated smoke pipeline with config: {config_path}", flush=True)
    for cmd in commands:
        _run(cmd)
    print("Pipeline run complete!")


if __name__ == "__main__":
    main()
