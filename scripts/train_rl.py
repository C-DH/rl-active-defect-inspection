"""Stage 2: Train Double DQN or PPO on cached features and select best checkpoint on val Macro F1."""

from __future__ import annotations

import argparse
import os
from pathlib import Path
import random
import sys
import time
from typing import Any, Dict, List

import numpy as np
import torch
import yaml

ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from src.agents.ddqn import DDQNAgent
from src.agents.ppo import PPOAgent
from src.env import DefectInspectionEnv
from src.utils.logger import CSVLogger, ensure_dir, save_checkpoint
from src.utils.metrics import compute_classification_and_inspection_metrics


def set_seed(seed: int) -> None:
    n_threads = int(os.environ.get("OMP_NUM_THREADS", min(4, os.cpu_count() or 1)))
    torch.set_num_threads(max(1, n_threads))
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def evaluate_cached_val(
    agent: Any,
    algo: str,
    val_env: DefectInspectionEnv,
) -> Dict[str, float]:
    """Evaluate RL agent deterministically across the entire imbalanced val split."""
    y_true: List[int] = []
    y_pred: List[int] = []
    glimpses: List[int] = []
    defect_hits: List[int] = []
    first_hits: List[int] = []
    returns: List[float] = []

    for idx in range(val_env.num_samples):
        obs, _ = val_env.reset(options={"index": idx})
        done = False
        ep_ret = 0.0
        term_info: Dict[str, Any] = {}
        while not done:
            if algo == "ddqn":
                action = agent.select_action(obs, epsilon=0.0)
            else:
                action, _, _ = agent.select_action(obs, deterministic=True)
            obs, rew, terminated, truncated, term_info = val_env.step(action)
            ep_ret += rew
            done = terminated or truncated

        y_true.append(int(term_info["y_img"]))
        y_pred.append(int(term_info["pred_label"]))
        glimpses.append(int(term_info["glimpses"]))
        defect_hits.append(int(term_info["has_hit_defect"]))
        first_hits.append(int(term_info["first_glimpse_hit"]))
        returns.append(ep_ret)

    metrics = compute_classification_and_inspection_metrics(
        y_true=y_true,
        y_pred=y_pred,
        glimpses=glimpses,
        defect_hits=defect_hits,
        first_glimpse_hits=first_hits,
    )
    metrics["avg_return"] = float(np.mean(returns))
    return metrics


def make_run_name(
    algo: str,
    lambda_cost: float,
    reward_mode: str,
    use_global_spatial_map: bool,
    seed: int,
) -> str:
    map_tag = "map1" if use_global_spatial_map else "map0"
    lam_str = f"{lambda_cost:.2f}".replace(".", "p")
    return f"{algo}_lam{lam_str}_{reward_mode}_{map_tag}_seed{seed}"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Stage 2: Train DDQN or PPO on deterministic feature cache.")
    parser.add_argument("--config", type=str, default="configs/default.yaml")
    parser.add_argument("--algo", type=str, required=True, choices=["ddqn", "ppo"])
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--lambda_cost", type=float, default=None)
    parser.add_argument("--reward_mode", type=str, default=None, choices=["shaped", "sparse"])
    parser.add_argument("--no_global_spatial_map", action="store_true")
    parser.add_argument("--episodes", type=int, default=None)
    parser.add_argument("--eval_interval", type=int, default=None)
    parser.add_argument("--defect_sample_prob", type=float, default=None)
    parser.add_argument("--fp_reward", type=float, default=None)
    parser.add_argument("--val_recall_constraint", type=float, default=None)
    parser.add_argument("--run_name", type=str, default=None)
    parser.add_argument("--device", type=str, default=None)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    with open(args.config, "r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)

    seed = int(args.seed)
    set_seed(seed)
    rng = np.random.default_rng(seed)

    device = torch.device(args.device) if args.device else torch.device(
        "cuda" if torch.cuda.is_available() else "cpu"
    )

    env_cfg = cfg["env"]
    lambda_cost = float(args.lambda_cost if args.lambda_cost is not None else env_cfg["lambda_cost"])
    reward_mode = args.reward_mode or env_cfg["reward_mode"]
    beta_shaping = float(env_cfg["beta_shaping"]) if reward_mode == "shaped" else 0.0
    use_global_spatial_map = not args.no_global_spatial_map
    if args.no_global_spatial_map is False and "use_global_spatial_map" in env_cfg:
        use_global_spatial_map = bool(env_cfg["use_global_spatial_map"])

    run_name = args.run_name or make_run_name(
        args.algo, lambda_cost, reward_mode, use_global_spatial_map, seed
    )

    proc_dir = Path(cfg["data"]["processed_dir"])
    train_cache = torch.load(proc_dir / "train_cache.pt", map_location="cpu", weights_only=False)
    val_cache = torch.load(proc_dir / "val_cache.pt", map_location="cpu", weights_only=False)

    rew_cfg = env_cfg["rewards"]
    defect_sample_prob = float(
        args.defect_sample_prob if args.defect_sample_prob is not None else env_cfg["defect_sample_prob"]
    )
    fp_reward = float(args.fp_reward if args.fp_reward is not None else rew_cfg["fp"])
    train_env = DefectInspectionEnv(
        data_source=train_cache,
        mode="cached",
        max_glimpses=int(env_cfg["max_glimpses"]),
        lambda_cost=lambda_cost,
        beta_shaping=beta_shaping,
        defect_sample_prob=defect_sample_prob,
        balanced_sampling=True,
        use_global_spatial_map=use_global_spatial_map,
        tp_reward=float(rew_cfg["tp"]),
        tn_reward=float(rew_cfg["tn"]),
        fp_reward=fp_reward,
        fn_reward=float(rew_cfg["fn"]),
    )
    val_env = DefectInspectionEnv(
        data_source=val_cache,
        mode="cached",
        max_glimpses=int(env_cfg["max_glimpses"]),
        lambda_cost=lambda_cost,
        beta_shaping=beta_shaping,
        balanced_sampling=False,
        use_global_spatial_map=use_global_spatial_map,
        tp_reward=float(rew_cfg["tp"]),
        tn_reward=float(rew_cfg["tn"]),
        fp_reward=fp_reward,
        fn_reward=float(rew_cfg["fn"]),
    )

    ckpt_dir = ensure_dir(cfg["paths"]["checkpoints_dir"])
    logs_dir = ensure_dir(cfg["paths"]["logs_dir"])
    ckpt_path = ckpt_dir / f"{run_name}_best.pt"
    log_path = logs_dir / f"train_{run_name}.csv"

    logger = CSVLogger(
        log_path,
        [
            "episode",
            "env_steps",
            "train_avg_return",
            "train_loss",
            "val_macro_f1",
            "val_defect_recall",
            "val_balanced_acc",
            "val_avg_glimpses",
            "val_defect_hit_rate",
            "val_first_glimpse_hit_rate",
        ],
    )

    recall_constraint = float(
        args.val_recall_constraint
        if args.val_recall_constraint is not None
        else cfg["evaluation"].get("val_recall_constraint", 0.80)
    )
    gamma = float(cfg["rl"]["gamma"])

    t_start = time.perf_counter()
    best_constrained_score = -1.0
    best_constrained_f1 = -1.0
    best_fallback_score = -1.0
    best_fallback_f1 = -1.0
    has_constrained_ckpt = False

    def _maybe_save(agent_obj: Any, ep: int, val_m: Dict[str, float]) -> None:
        nonlocal best_constrained_score, best_constrained_f1
        nonlocal best_fallback_score, best_fallback_f1, has_constrained_ckpt
        f1 = val_m["macro_f1"]
        rec = val_m["defect_recall"]
        score = f1 + 0.05 * val_m["defect_hit_rate"]
        should_save = False
        if rec >= recall_constraint:
            if not has_constrained_ckpt or score >= best_constrained_score:
                has_constrained_ckpt = True
                best_constrained_score = score
                best_constrained_f1 = f1
                should_save = True
        elif not has_constrained_ckpt and score >= best_fallback_score:
            best_fallback_score = score
            best_fallback_f1 = f1
            should_save = True

        if should_save:
            variant = "tuned" if (abs(defect_sample_prob - 0.35) > 1e-6 or abs(fp_reward - (-1.0)) > 1e-6) else "v1"
            save_checkpoint(
                {
                    "algo": args.algo,
                    "variant": variant,
                    "run_name": run_name,
                    "seed": seed,
                    "lambda_cost": lambda_cost,
                    "beta_shaping": beta_shaping,
                    "reward_mode": reward_mode,
                    "use_global_spatial_map": use_global_spatial_map,
                    "defect_sample_prob": defect_sample_prob,
                    "fp_reward": fp_reward,
                    "target_episodes": int(args.episodes if args.episodes is not None else cfg["rl"][args.algo]["episodes"]),
                    "episode": ep,
                    "val_metrics": val_m,
                    "agent_state": agent_obj.state_dict(),
                },
                ckpt_path,
            )

    if args.algo == "ddqn":
        d_cfg = cfg["rl"]["ddqn"]
        episodes = int(args.episodes if args.episodes is not None else d_cfg["episodes"])
        eval_interval = int(args.eval_interval if args.eval_interval is not None else d_cfg["eval_interval"])
        agent = DDQNAgent(
            device=device,
            lr=float(d_cfg["lr"]),
            gamma=gamma,
            target_update_freq=int(d_cfg["target_update_freq"]),
            grad_clip=float(d_cfg["grad_clip"]),
            buffer_capacity=int(d_cfg["buffer_capacity"]),
        )
        eps_start = float(d_cfg["eps_start"])
        eps_end = float(d_cfg["eps_end"])
        eps_decay_eps = min(int(d_cfg["eps_decay_episodes"]), max(1, int(0.75 * episodes)))
        batch_size = int(d_cfg["batch_size"])
        learning_starts = min(int(d_cfg["learning_starts"]), max(64, episodes // 5))
        train_freq = max(1, int(d_cfg.get("train_freq", 4)))

        env_steps = 0
        recent_returns: List[float] = []
        recent_losses: List[float] = []

        for ep in range(1, episodes + 1):
            frac = min(1.0, float(ep - 1) / float(eps_decay_eps))
            eps = eps_start + frac * (eps_end - eps_start)

            obs, _ = train_env.reset(seed=seed * 10000 + ep if ep == 1 else None)
            done = False
            ep_ret = 0.0
            while not done:
                action = agent.select_action(obs, epsilon=eps, rng=rng)
                next_obs, rew, terminated, truncated, _ = train_env.step(action)
                done = terminated or truncated
                agent.buffer.add(obs, action, rew, next_obs, done)
                obs = next_obs
                ep_ret += rew
                env_steps += 1

                if env_steps >= learning_starts and env_steps % train_freq == 0:
                    loss_val = agent.update(batch_size=batch_size, rng=rng)
                    if loss_val is not None:
                        recent_losses.append(loss_val)

            recent_returns.append(ep_ret)
            if ep % eval_interval == 0 or ep == episodes:
                val_m = evaluate_cached_val(agent, "ddqn", val_env)
                _maybe_save(agent, ep, val_m)
                avg_ret = float(np.mean(recent_returns)) if recent_returns else 0.0
                avg_loss = float(np.mean(recent_losses)) if recent_losses else 0.0
                logger.log(
                    {
                        "episode": ep,
                        "env_steps": env_steps,
                        "train_avg_return": f"{avg_ret:.4f}",
                        "train_loss": f"{avg_loss:.4f}",
                        "val_macro_f1": f"{val_m['macro_f1']:.4f}",
                        "val_defect_recall": f"{val_m['defect_recall']:.4f}",
                        "val_balanced_acc": f"{val_m['balanced_accuracy']:.4f}",
                        "val_avg_glimpses": f"{val_m['avg_glimpses']:.2f}",
                        "val_defect_hit_rate": f"{val_m['defect_hit_rate']:.4f}",
                        "val_first_glimpse_hit_rate": f"{val_m['first_glimpse_hit_rate']:.4f}",
                    }
                )
                recent_returns.clear()
                recent_losses.clear()

    else:
        p_cfg = cfg["rl"]["ppo"]
        episodes = int(args.episodes if args.episodes is not None else p_cfg["episodes"])
        eval_interval = int(args.eval_interval if args.eval_interval is not None else p_cfg["eval_interval"])
        rollout_steps = min(int(p_cfg["rollout_steps"]), max(64, episodes // 3))
        agent_ppo = PPOAgent(
            device=device,
            lr=float(p_cfg["lr"]),
            gamma=gamma,
            gae_lambda=float(p_cfg["gae_lambda"]),
            clip_eps=float(p_cfg["clip_eps"]),
            vf_coef=float(p_cfg["vf_coef"]),
            ent_coef=float(p_cfg["ent_coef"]),
            max_grad_norm=float(p_cfg["max_grad_norm"]),
            update_epochs=int(p_cfg["update_epochs"]),
            minibatch_size=int(p_cfg["minibatch_size"]),
        )

        env_steps = 0
        recent_returns = []
        recent_losses = []

        for ep in range(1, episodes + 1):
            obs, _ = train_env.reset(seed=seed * 10000 + ep if ep == 1 else None)
            done = False
            ep_ret = 0.0
            while not done:
                action, log_prob, val = agent_ppo.select_action(obs, deterministic=False)
                next_obs, rew, terminated, truncated, _ = train_env.step(action)
                done = terminated or truncated
                agent_ppo.buffer.add(obs, action, log_prob, val, rew, done)
                obs = next_obs
                ep_ret += rew
                env_steps += 1

                if len(agent_ppo.buffer) >= rollout_steps:
                    last_val = 0.0 if done else agent_ppo.predict_value(obs)
                    stats = agent_ppo.update(last_value=last_val, rng=rng)
                    recent_losses.append(stats["total_loss"])

            recent_returns.append(ep_ret)
            if ep == episodes and len(agent_ppo.buffer) > 0:
                stats = agent_ppo.update(last_value=0.0, rng=rng)
                recent_losses.append(stats["total_loss"])

            if ep % eval_interval == 0 or ep == episodes:
                val_m = evaluate_cached_val(agent_ppo, "ppo", val_env)
                _maybe_save(agent_ppo, ep, val_m)
                avg_ret = float(np.mean(recent_returns)) if recent_returns else 0.0
                avg_loss = float(np.mean(recent_losses)) if recent_losses else 0.0
                logger.log(
                    {
                        "episode": ep,
                        "env_steps": env_steps,
                        "train_avg_return": f"{avg_ret:.4f}",
                        "train_loss": f"{avg_loss:.4f}",
                        "val_macro_f1": f"{val_m['macro_f1']:.4f}",
                        "val_defect_recall": f"{val_m['defect_recall']:.4f}",
                        "val_balanced_acc": f"{val_m['balanced_accuracy']:.4f}",
                        "val_avg_glimpses": f"{val_m['avg_glimpses']:.2f}",
                        "val_defect_hit_rate": f"{val_m['defect_hit_rate']:.4f}",
                        "val_first_glimpse_hit_rate": f"{val_m['first_glimpse_hit_rate']:.4f}",
                    }
                )
                recent_returns.clear()
                recent_losses.clear()

    elapsed = time.perf_counter() - t_start
    best_f1_disp = best_constrained_f1 if has_constrained_ckpt else best_fallback_f1
    print(
        f"[{run_name}] Training complete in {elapsed:.1f}s | Best Val Macro F1: {best_f1_disp:.4f} "
        f"(constrained={has_constrained_ckpt}) -> {ckpt_path}"
    )


if __name__ == "__main__":
    n_threads = int(os.environ.get("OMP_NUM_THREADS", min(4, os.cpu_count() or 1)))
    torch.set_num_threads(max(1, n_threads))
    torch.set_num_interop_threads(1)
    main()
