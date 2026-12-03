"""On-Demand Test Set Evaluation, Exact MACs, Synchronized Batch-1 Latency, and 95% t-CI Aggregation."""

from __future__ import annotations

import argparse
from collections import defaultdict
import json
import os
from pathlib import Path
import platform
import shutil
import sys
import tempfile
from typing import Any, Callable, Dict, List, Tuple

import numpy as np
import torch
import yaml

ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from src.agents.baselines import (
    AlwaysGoodBaseline,
    FullScanBaseline,
    GlobalOnlyBaseline,
    RandomGlimpseBaseline,
    SaliencyHeuristicBaseline,
    tune_thresholds_on_val,
)
from src.agents.ddqn import DDQNAgent
from src.agents.ppo import PPOAgent
from src.env import DefectInspectionEnv
from src.models import GlobalCNN, PatchCNN
from src.utils.compute_cost import compute_episode_macs, compute_model_macs, measure_on_demand_latency
from src.utils.logger import CSVLogger, ensure_dir, load_checkpoint
from src.utils.metrics import compute_classification_and_inspection_metrics, compute_student_t_ci


def evaluate_baseline_on_demand(
    baseline: Any,
    env: DefectInspectionEnv,
    seed: int,
    device: torch.device,
    warmup_iters: int,
    measure_latency: bool = True,
) -> Dict[str, Any]:
    """Run baseline on all test samples in On-Demand mode and optionally time Batch-1 latency."""
    rng = np.random.default_rng(seed)
    y_true: List[int] = []
    y_pred: List[int] = []
    glimpses: List[int] = []
    defect_hits: List[int] = []
    first_hits: List[int] = []

    for idx in range(env.num_samples):
        info = baseline.run_episode(env, idx, rng)
        y_true.append(int(info["y_img"]))
        y_pred.append(int(info["pred_label"]))
        glimpses.append(int(info["glimpses"]))
        defect_hits.append(int(info["has_hit_defect"]))
        first_hits.append(int(info["first_glimpse_hit"]))

    metrics = compute_classification_and_inspection_metrics(
        y_true=y_true,
        y_pred=y_pred,
        glimpses=glimpses,
        defect_hits=defect_hits,
        first_glimpse_hits=first_hits,
    )

    if measure_latency:
        lat_rng = np.random.default_rng(seed + 999)
        lat = measure_on_demand_latency(
            lambda i: baseline.run_episode(env, i, lat_rng),
            num_samples=env.num_samples,
            device=device,
            warmup_iters=warmup_iters,
        )
    else:
        lat = {"mean_ms": 0.0, "std_ms": 0.0, "p50_ms": 0.0, "p95_ms": 0.0}

    metrics.update(lat)
    return metrics


def run_single_rl_episode(
    agent: Any,
    algo: str,
    env: DefectInspectionEnv,
    sample_index: int,
) -> Dict[str, Any]:
    obs, _ = env.reset(options={"index": sample_index})
    done = False
    term_info: Dict[str, Any] = {}
    while not done:
        if algo == "ddqn":
            action = agent.select_action(obs, epsilon=0.0)
        else:
            action, _, _ = agent.select_action(obs, deterministic=True)
        obs, _, terminated, truncated, term_info = env.step(action)
        done = terminated or truncated
    return term_info


def evaluate_rl_on_demand(
    agent: Any,
    algo: str,
    env: DefectInspectionEnv,
    device: torch.device,
    warmup_iters: int,
    save_trajectories: bool = False,
) -> Tuple[Dict[str, Any], List[Dict[str, Any]]]:
    """Evaluate a trained RL checkpoint strictly in On-Demand test mode."""
    y_true: List[int] = []
    y_pred: List[int] = []
    glimpses: List[int] = []
    defect_hits: List[int] = []
    first_hits: List[int] = []
    trajectories: List[Dict[str, Any]] = []

    for idx in range(env.num_samples):
        info = run_single_rl_episode(agent, algo, env, idx)
        y_true.append(int(info["y_img"]))
        y_pred.append(int(info["pred_label"]))
        glimpses.append(int(info["glimpses"]))
        defect_hits.append(int(info["has_hit_defect"]))
        first_hits.append(int(info["first_glimpse_hit"]))
        if save_trajectories and int(info["y_img"]) == 1:
            trajectories.append(
                {
                    "sample_index": idx,
                    "sample_id": info["sample_id"],
                    "y_img": int(info["y_img"]),
                    "pred_label": int(info["pred_label"]),
                    "glimpses": int(info["glimpses"]),
                    "has_hit_defect": int(info["has_hit_defect"]),
                    "glimpse_history": info["glimpse_history"],
                }
            )

    metrics = compute_classification_and_inspection_metrics(
        y_true=y_true,
        y_pred=y_pred,
        glimpses=glimpses,
        defect_hits=defect_hits,
        first_glimpse_hits=first_hits,
    )
    lat = measure_on_demand_latency(
        lambda i: run_single_rl_episode(agent, algo, env, i),
        num_samples=env.num_samples,
        device=device,
        warmup_iters=warmup_iters,
    )
    metrics.update(lat)
    return metrics, trajectories


def build_rl_group_key(payload: Dict[str, Any], ckpt_path: Path) -> Tuple[str, str]:
    """Build an unambiguous group key separating v1 and tuned checkpoints by training regime."""
    algo = str(payload["algo"]).upper()
    lam = float(payload["lambda_cost"])
    rew_mode = str(payload["reward_mode"])
    use_map = bool(payload["use_global_spatial_map"])
    map_str = "on" if use_map else "off"

    variant = payload.get("variant")
    if variant is None:
        p_def = payload.get("defect_sample_prob")
        fp_r = payload.get("fp_reward")
        if p_def is not None or fp_r is not None:
            is_tuned = (p_def is not None and abs(float(p_def) - 0.35) > 1e-6) or (
                fp_r is not None and abs(float(fp_r) - (-1.0)) > 1e-6
            )
            variant = "tuned" if is_tuned else "v1"
        else:
            variant = "tuned" if "tuned" in ckpt_path.stem.lower() else "v1"

    variant_str = str(variant)
    if variant_str == "tuned":
        p_def = float(payload.get("defect_sample_prob", 0.22))
        fp_r = float(payload.get("fp_reward", -1.5))
        return (
            f"{algo}-Tuned (lam={lam:.2f}, {rew_mode}, map={map_str}, p={p_def:.2f}, fp={fp_r:.1f})",
            variant_str,
        )
    return f"{algo} (lam={lam:.2f}, {rew_mode}, map={map_str})", variant_str


def validate_unique_rl_checkpoint_seeds(
    ckpt_paths: List[Path],
    map_location: torch.device | str = "cpu",
) -> List[Tuple[Path, Dict[str, Any], str, str]]:
    """Pre-flight check that no RL evaluation group contains duplicate seeds before writing any CSV."""
    loaded: List[Tuple[Path, Dict[str, Any], str, str]] = []
    seen_seeds: Dict[str, Dict[int, Path]] = defaultdict(dict)
    for ckpt_path in ckpt_paths:
        payload = load_checkpoint(ckpt_path, map_location=map_location)
        group_key, variant = build_rl_group_key(payload, ckpt_path)
        seed = int(payload["seed"])
        if seed in seen_seeds[group_key]:
            raise ValueError(
                f"Duplicate seed {seed} detected in evaluation group '{group_key}': "
                f"{seen_seeds[group_key][seed].name} and {ckpt_path.name}"
            )
        seen_seeds[group_key][seed] = ckpt_path
        loaded.append((ckpt_path, payload, group_key, variant))
    return loaded


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="On-Demand Test Set Evaluation with MACs and Batch-1 Latency.")
    parser.add_argument("--config", type=str, default="configs/default.yaml")
    parser.add_argument("--device", type=str, default=None)
    parser.add_argument("--warmup_iters", type=int, default=None)
    parser.add_argument("--skip_heuristic_sweep", action="store_true")
    parser.add_argument("--output_dir", type=str, default=None, help="Optional directory override for eval CSVs.")
    return parser.parse_args()


def main() -> None:
    n_threads = int(os.environ.get("OMP_NUM_THREADS", min(4, os.cpu_count() or 1)))
    torch.set_num_threads(max(1, n_threads))
    args = parse_args()
    with open(args.config, "r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)

    device = torch.device(args.device) if args.device else torch.device(
        "cuda" if torch.cuda.is_available() else "cpu"
    )
    print(f"On-Demand Test Evaluation running on device: {device}")

    proc_dir = Path(cfg["data"]["processed_dir"])
    ckpt_dir = Path(cfg["paths"]["checkpoints_dir"])
    logs_dir = ensure_dir(args.output_dir or cfg["paths"]["logs_dir"])
    warmup_iters = int(args.warmup_iters if args.warmup_iters is not None else cfg["evaluation"]["warmup_iters"])

    # Pre-flight validation BEFORE opening/overwriting any evaluation CSV
    rl_ckpts = sorted(
        p for p in ckpt_dir.glob("*_best.pt") if p.name not in ("global_cnn_best.pt", "patch_cnn_best.pt")
    )
    preloaded_rl = validate_unique_rl_checkpoint_seeds(rl_ckpts, map_location=device)

    # Stage all evaluation outputs into a temporary directory and promote only on full success
    staging_dir = Path(tempfile.mkdtemp(prefix=".eval_staging_", dir=str(logs_dir)))
    try:
        _run_staged_evaluation(
            args=args,
            cfg=cfg,
            device=device,
            proc_dir=proc_dir,
            ckpt_dir=ckpt_dir,
            staging_dir=staging_dir,
            warmup_iters=warmup_iters,
            preloaded_rl=preloaded_rl,
        )
        for staged_file in staging_dir.iterdir():
            if staged_file.is_file():
                os.replace(staged_file, logs_dir / staged_file.name)
    finally:
        shutil.rmtree(staging_dir, ignore_errors=True)

    print(f"Evaluation complete. Reports saved in {logs_dir}/")


def _run_staged_evaluation(
    args: argparse.Namespace,
    cfg: Dict[str, Any],
    device: torch.device,
    proc_dir: Path,
    ckpt_dir: Path,
    staging_dir: Path,
    warmup_iters: int,
    preloaded_rl: List[Tuple[Path, Dict[str, Any], str, str]],
) -> None:
    logs_dir = staging_dir
    test_data = torch.load(proc_dir / "test_split.pt", map_location="cpu", weights_only=False)

    global_cnn = GlobalCNN().to(device)
    patch_cnn = PatchCNN().to(device)
    global_ckpt = load_checkpoint(ckpt_dir / "global_cnn_best.pt", map_location=device)
    patch_ckpt = load_checkpoint(ckpt_dir / "patch_cnn_best.pt", map_location=device)
    global_cnn.load_state_dict(global_ckpt["model"])
    patch_cnn.load_state_dict(patch_ckpt["model"])
    global_cnn.eval()
    patch_cnn.eval()

    thresh_path = Path(cfg["paths"]["logs_dir"]) / "stage1_thresholds.json"
    if thresh_path.exists():
        with open(thresh_path, "r", encoding="utf-8") as f:
            thresholds = json.load(f)
    else:
        val_cache = torch.load(proc_dir / "val_cache.pt", map_location="cpu", weights_only=False)
        thresholds = tune_thresholds_on_val(val_cache)

    tau_global = float(thresholds["tau_global"])
    tau_patch = float(thresholds["tau_patch"])

    # Compute exact base module MACs separately for DDQN and PPO policy networks
    sample_qnet = DDQNAgent(device=device).online_net
    sample_ac = PPOAgent(device=device).actor_critic
    ddqn_macs = compute_model_macs(global_cnn, patch_cnn, policy_net=sample_qnet, device=device)
    ppo_macs = compute_model_macs(global_cnn, patch_cnn, policy_net=sample_ac, device=device)
    print(
        f"Module MACs: GlobalCNN={ddqn_macs['global_cnn_macs']:,}, "
        f"PatchCNN={ddqn_macs['patch_cnn_macs']:,}, "
        f"DDQN-Policy={ddqn_macs['policy_net_macs']:,}, PPO-AC={ppo_macs['policy_net_macs']:,}"
    )

    per_run_fields = [
        "group",
        "method",
        "algo",
        "lambda_cost",
        "reward_mode",
        "use_global_spatial_map",
        "budget",
        "seed",
        "macro_f1",
        "defect_recall",
        "fnr",
        "fpr",
        "precision",
        "balanced_accuracy",
        "accuracy",
        "defect_hit_rate",
        "first_glimpse_hit_rate",
        "avg_glimpses",
        "avg_glimpses_good",
        "avg_glimpses_defect",
        "glimpse_ratio_pct",
        "actual_macs_m",
        "mean_ms",
        "std_ms",
        "p50_ms",
        "p95_ms",
    ]
    per_run_logger = CSVLogger(logs_dir / "eval_per_run.csv", per_run_fields)
    grouped_rows: Dict[str, List[Dict[str, float]]] = defaultdict(list)
    grouped_meta: Dict[str, Dict[str, Any]] = {}

    seeds = [int(s) for s in cfg["project"]["seeds"]]
    max_glimpses_default = int(cfg["env"]["max_glimpses"])

    def _record_row(group_key: str, meta: Dict[str, Any], m: Dict[str, Any], macs_val: float) -> None:
        row = dict(meta)
        row.update(m)
        row["actual_macs_m"] = macs_val / 1e6
        per_run_logger.log({k: (f"{row[k]:.4f}" if isinstance(row[k], float) else row[k]) for k in per_run_fields})
        grouped_rows[group_key].append(row)
        grouped_meta[group_key] = meta

    # 1. Evaluate 5 deterministic / seeded Baselines on Test Set (On-Demand)
    # Non-Global baselines run with run_global_cnn=False so MACs and Latency scopes match 100%
    env_k8_global = DefectInspectionEnv(
        data_source=test_data,
        mode="on_demand",
        global_cnn=global_cnn,
        patch_cnn=patch_cnn,
        device=device,
        max_glimpses=max_glimpses_default,
        balanced_sampling=False,
        run_global_cnn=True,
    )
    env_k8_noglobal = DefectInspectionEnv(
        data_source=test_data,
        mode="on_demand",
        global_cnn=None,
        patch_cnn=patch_cnn,
        device=device,
        max_glimpses=max_glimpses_default,
        balanced_sampling=False,
        run_global_cnn=False,
    )
    env_k32_noglobal = DefectInspectionEnv(
        data_source=test_data,
        mode="on_demand",
        global_cnn=None,
        patch_cnn=patch_cnn,
        device=device,
        max_glimpses=32,
        balanced_sampling=False,
        run_global_cnn=False,
    )

    baseline_specs = [
        ("Always-Good", AlwaysGoodBaseline(), env_k8_noglobal, False, False, 0, False),
        ("Global-Only", GlobalOnlyBaseline(tau_global=tau_global), env_k8_global, True, False, 0, False),
        ("Random-Glimpse (K=8)", RandomGlimpseBaseline(budget=8, tau_patch=tau_patch), env_k8_noglobal, False, False, 8, True),
        ("Saliency-Heuristic (K=8)", SaliencyHeuristicBaseline(budget=8, tau_patch=tau_patch), env_k8_noglobal, False, False, 8, False),
        ("FullScanBaseline (K=32)", FullScanBaseline(tau_patch=tau_patch), env_k32_noglobal, False, False, 32, False),
    ]

    for b_name, b_obj, b_env, use_g_mac, use_p_mac, b_budget, is_stochastic in baseline_specs:
        eval_seeds = seeds if is_stochastic else [seeds[0]]
        for s in eval_seeds:
            m = evaluate_baseline_on_demand(b_obj, b_env, seed=s, device=device, warmup_iters=warmup_iters)
            macs_val = compute_episode_macs(
                m["avg_glimpses"],
                ddqn_macs,
                use_global_cnn=use_g_mac,
                use_policy_net=use_p_mac,
            )
            _record_row(
                b_name,
                {
                    "group": b_name,
                    "method": b_name,
                    "algo": "baseline",
                    "lambda_cost": 0.0,
                    "reward_mode": "na",
                    "use_global_spatial_map": True,
                    "budget": b_budget,
                    "seed": s,
                },
                m,
                macs_val,
            )
            print(f"[Baseline] {b_name} (seed={s}) | Macro F1={m['macro_f1']:.4f} | Recall={m['defect_recall']:.4f} | Glimpses={m['avg_glimpses']:.2f} | MACs={macs_val/1e6:.3f}M")

    # 2. Evaluate Heuristic Budget Sweep for Pareto Curve (Exp 2)
    if not args.skip_heuristic_sweep:
        pareto_logger = CSVLogger(
            logs_dir / "eval_heuristic_pareto.csv",
            ["method", "budget", "seed", "macro_f1", "defect_recall", "avg_glimpses", "actual_macs_m"],
        )
        for k in cfg["experiments"]["heuristic_budgets"]:
            k_int = int(k)
            env_k = DefectInspectionEnv(
                data_source=test_data,
                mode="on_demand",
                global_cnn=None,
                patch_cnn=patch_cnn,
                device=device,
                max_glimpses=k_int,
                balanced_sampling=False,
                run_global_cnn=False,
            )
            for s in seeds:
                m_rand = evaluate_baseline_on_demand(
                    RandomGlimpseBaseline(budget=k_int, tau_patch=tau_patch),
                    env_k,
                    seed=s,
                    device=device,
                    warmup_iters=0,
                    measure_latency=False,
                )
                macs_r = compute_episode_macs(m_rand["avg_glimpses"], ddqn_macs, use_global_cnn=False, use_policy_net=False)
                pareto_logger.log(
                    {
                        "method": "Random-Glimpse",
                        "budget": k_int,
                        "seed": s,
                        "macro_f1": f"{m_rand['macro_f1']:.4f}",
                        "defect_recall": f"{m_rand['defect_recall']:.4f}",
                        "avg_glimpses": f"{m_rand['avg_glimpses']:.4f}",
                        "actual_macs_m": f"{macs_r / 1e6:.4f}",
                    }
                )

            m_sal = evaluate_baseline_on_demand(
                SaliencyHeuristicBaseline(budget=k_int, tau_patch=tau_patch),
                env_k,
                seed=seeds[0],
                device=device,
                warmup_iters=0,
                measure_latency=False,
            )
            macs_s = compute_episode_macs(m_sal["avg_glimpses"], ddqn_macs, use_global_cnn=False, use_policy_net=False)
            pareto_logger.log(
                {
                    "method": "Saliency-Heuristic",
                    "budget": k_int,
                    "seed": seeds[0],
                    "macro_f1": f"{m_sal['macro_f1']:.4f}",
                    "defect_recall": f"{m_sal['defect_recall']:.4f}",
                    "avg_glimpses": f"{m_sal['avg_glimpses']:.4f}",
                    "actual_macs_m": f"{macs_s / 1e6:.4f}",
                }
            )

    # 3. Evaluate all pre-validated RL checkpoints in results/checkpoints/
    saved_trajectories: Dict[str, List[Dict[str, Any]]] = {}

    for ckpt_path, payload, group_key, variant in preloaded_rl:
        algo = str(payload["algo"])
        seed = int(payload["seed"])
        lam = float(payload["lambda_cost"])
        rew_mode = str(payload["reward_mode"])
        use_map = bool(payload["use_global_spatial_map"])

        if algo == "ddqn":
            agent: Any = DDQNAgent(device=device)
        else:
            agent = PPOAgent(device=device)
        agent.load_state_dict(payload["agent_state"])

        env_rl = DefectInspectionEnv(
            data_source=test_data,
            mode="on_demand",
            global_cnn=global_cnn,
            patch_cnn=patch_cnn,
            device=device,
            max_glimpses=max_glimpses_default,
            lambda_cost=lam,
            beta_shaping=float(payload["beta_shaping"]),
            balanced_sampling=False,
            use_global_spatial_map=use_map,
        )

        is_traj_target = (
            seed == seeds[0]
            and rew_mode == "shaped"
            and use_map
            and (abs(lam - 0.03) < 1e-6 or abs(lam - 0.05) < 1e-6)
        )
        m_rl, trajs = evaluate_rl_on_demand(
            agent,
            algo,
            env_rl,
            device=device,
            warmup_iters=warmup_iters,
            save_trajectories=is_traj_target,
        )
        if trajs:
            saved_trajectories[f"{algo}_{variant}_lam{lam:.2f}_seed{seed}"] = trajs

        algo_macs = ddqn_macs if algo == "ddqn" else ppo_macs
        macs_rl = compute_episode_macs(
            m_rl["avg_glimpses"],
            algo_macs,
            use_global_cnn=True,
            use_policy_net=True,
        )
        _record_row(
            group_key,
            {
                "group": group_key,
                "method": group_key,
                "algo": f"{algo}_{variant}" if variant == "tuned" else algo,
                "lambda_cost": lam,
                "reward_mode": rew_mode,
                "use_global_spatial_map": use_map,
                "budget": max_glimpses_default,
                "seed": seed,
            },
            m_rl,
            macs_rl,
        )
        print(
            f"[RL On-Demand] {group_key} seed={seed} | Macro F1={m_rl['macro_f1']:.4f} | "
            f"Recall={m_rl['defect_recall']:.4f} | Glimpses={m_rl['avg_glimpses']:.2f} | "
            f"MACs={macs_rl/1e6:.3f}M | Lat={m_rl['mean_ms']:.2f}ms"
        )

    if saved_trajectories:
        with open(logs_dir / "test_trajectories.json", "w", encoding="utf-8") as f:
            json.dump(saved_trajectories, f, indent=2)

    # 4. Aggregate across seeds with Student's t 95% CI
    metric_keys = [
        "macro_f1",
        "defect_recall",
        "fnr",
        "fpr",
        "precision",
        "balanced_accuracy",
        "defect_hit_rate",
        "first_glimpse_hit_rate",
        "avg_glimpses",
        "avg_glimpses_good",
        "avg_glimpses_defect",
        "glimpse_ratio_pct",
        "actual_macs_m",
        "mean_ms",
        "p50_ms",
        "p95_ms",
    ]
    summary_fields = ["group", "algo", "lambda_cost", "reward_mode", "use_global_spatial_map", "n_seeds"]
    for mk in metric_keys:
        summary_fields.extend([f"{mk}_mean", f"{mk}_ci95"])

    summary_logger = CSVLogger(logs_dir / "eval_summary_ci.csv", summary_fields)
    for g_key, rows in grouped_rows.items():
        group_seeds = [int(r["seed"]) for r in rows]
        if len(group_seeds) != len(set(group_seeds)):
            raise ValueError(f"Duplicate seeds detected in evaluation group '{g_key}': {group_seeds}")
        meta = grouped_meta[g_key]
        out_row: Dict[str, Any] = {
            "group": g_key,
            "algo": meta["algo"],
            "lambda_cost": meta["lambda_cost"],
            "reward_mode": meta["reward_mode"],
            "use_global_spatial_map": meta["use_global_spatial_map"],
            "n_seeds": len(rows),
        }
        for mk in metric_keys:
            stats = compute_student_t_ci([float(r[mk]) for r in rows])
            out_row[f"{mk}_mean"] = f"{stats['mean']:.4f}"
            out_row[f"{mk}_ci95"] = f"{stats['ci95']:.4f}"
        summary_logger.log(out_row)

    with open(logs_dir / "eval_run_meta.json", "w", encoding="utf-8") as f:
        json.dump(
            {
                "device": str(device),
                "cpu_model": platform.processor(),
                "platform": platform.platform(),
                "torch_num_threads": int(torch.get_num_threads()),
                "omp_num_threads": os.environ.get("OMP_NUM_THREADS"),
                "warmup_iters": int(warmup_iters),
                "batch_size": 1,
                "n_test_samples": int(len(test_data["y_img"])),
                "rl_checkpoint_count": int(len(preloaded_rl)),
                "config": str(args.config),
                "command": " ".join(sys.argv),
            },
            f,
            indent=2,
        )


if __name__ == "__main__":
    n_threads = int(os.environ.get("OMP_NUM_THREADS", min(4, os.cpu_count() or 1)))
    torch.set_num_threads(max(1, n_threads))
    torch.set_num_interop_threads(1)
    main()
