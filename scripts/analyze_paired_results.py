"""Compute paired per-seed ablation deltas, PPO early-stop diagnostics, and trajectory summaries."""

from __future__ import annotations

import csv
import json
from pathlib import Path
import sys
from typing import Dict, List

import numpy as np
import torch

ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from src.agents.ppo import PPOAgent
from src.env import ACTION_DECLARE_DEFECT, ACTION_DECLARE_GOOD, DefectInspectionEnv
from src.models import GlobalCNN, PatchCNN
from src.utils.logger import load_checkpoint
from src.utils.metrics import compute_student_t_ci


def main() -> None:
    logs_dir = ROOT_DIR / "results" / "logs"
    rows = list(csv.DictReader(open(logs_dir / "eval_per_run.csv", encoding="utf-8")))
    by_g: Dict[str, Dict[int, Dict[str, str]]] = {}
    for r in rows:
        by_g.setdefault(r["group"], {})[int(r["seed"])] = r

    seeds = [42, 43, 44, 45, 46]
    metrics = [
        "macro_f1",
        "defect_recall",
        "fpr",
        "precision",
        "avg_glimpses",
        "actual_macs_m",
        "defect_hit_rate",
        "first_glimpse_hit_rate",
    ]

    pairs = {
        "full_minus_no_spatial_map": (
            "DDQN-Tuned (lam=0.05, shaped, map=on, p=0.22, fp=-1.5)",
            "DDQN-Tuned (lam=0.05, shaped, map=off, p=0.22, fp=-1.5)",
        ),
        "full_minus_no_shaping": (
            "DDQN-Tuned (lam=0.05, shaped, map=on, p=0.22, fp=-1.5)",
            "DDQN-Tuned (lam=0.05, sparse, map=on, p=0.22, fp=-1.5)",
        ),
        "tuned_lam0p03_minus_v1_lam0p05": (
            "DDQN-Tuned (lam=0.03, shaped, map=on, p=0.22, fp=-1.5)",
            "DDQN (lam=0.05, shaped, map=on)",
        ),
        "tuned_lam0p05_minus_v1_lam0p05": (
            "DDQN-Tuned (lam=0.05, shaped, map=on, p=0.22, fp=-1.5)",
            "DDQN (lam=0.05, shaped, map=on)",
        ),
    }

    paired_out: Dict[str, Dict[str, dict]] = {}
    for name, (g1, g2) in pairs.items():
        print(f"\n=== Paired Delta: {name} ===")
        paired_out[name] = {}
        for m in metrics:
            diffs = [float(by_g[g1][s][m]) - float(by_g[g2][s][m]) for s in seeds]
            st = compute_student_t_ci(diffs)
            paired_out[name][m] = {
                "mean": round(st["mean"], 4),
                "ci95": round(st["ci95"], 4),
                "per_seed": [round(d, 4) for d in diffs],
            }
            print(f"  {m:24s}: {st['mean']:+.4f} +/- {st['ci95']:.4f}  per_seed={[round(d, 4) for d in diffs]}")

    # Inspect trajectories
    tj = json.load(open(logs_dir / "test_trajectories.json", encoding="utf-8"))
    print("\n=== Saved Trajectories ===")
    for k, recs in tj.items():
        tp = [r for r in recs if r["pred_label"] == 1]
        fn = [r for r in recs if r["pred_label"] == 0]
        tp_g = [r for r in tp if r["glimpses"] >= 1]
        print(f"  {k}: total_def={len(recs)}, TP={len(tp)} (glimpses>=1: {len(tp_g)}), FN={len(fn)}")

    # PPO first-state action probability & 0-glimpse termination diagnostics on clean Test 1,004 (strictly On-Demand)
    proc_dir = ROOT_DIR / "data" / "processed"
    ckpt_dir = ROOT_DIR / "results" / "checkpoints"
    test_data = torch.load(proc_dir / "test_split.pt", map_location="cpu", weights_only=False)
    global_cnn = GlobalCNN().eval()
    global_cnn.load_state_dict(load_checkpoint(ckpt_dir / "global_cnn_best.pt", map_location=torch.device("cpu"))["model"])

    # Pre-run GlobalCNN on test_data["img_global"] to build exact initial state t=0 observations
    with torch.no_grad():
        g_out = global_cnn(test_data["img_global"])
    g_vecs = g_out["g"].numpy()
    p_globals = g_out["p_global"].numpy()
    f_maps = g_out["f_global_map"].numpy()
    y_t = test_data["y_img"].numpy()

    n_test = len(y_t)
    # Build t=0 observation tensors once
    grid_t0 = np.zeros((n_test, 51, 8, 4), dtype=np.float32)
    grid_t0[:, 35:51, :, :] = f_maps
    g_feat_t0 = np.concatenate([g_vecs, p_globals], axis=1).astype(np.float32)
    b_st_t0 = np.repeat(np.array([[1.0, 0.0, 0.0, 0.0]], dtype=np.float32), n_test, axis=0)

    grid_tensor = torch.from_numpy(grid_t0)
    g_feat_tensor = torch.from_numpy(g_feat_t0)
    b_st_tensor = torch.from_numpy(b_st_t0)

    term_prob_all: List[float] = []
    zero_all: List[float] = []
    zero_norm: List[float] = []
    zero_def: List[float] = []
    for s in seeds:
        ckpt = ckpt_dir / f"ppo_lam0p03_shaped_map1_seed{s}_best.pt"
        payload = load_checkpoint(ckpt, map_location=torch.device("cpu"))
        agent = PPOAgent(device=torch.device("cpu"))
        agent.load_state_dict(payload["agent_state"])
        agent.actor_critic.eval()

        with torch.no_grad():
            logits, _ = agent.actor_critic(grid_tensor, g_feat_tensor, b_st_tensor)
            probs = torch.softmax(logits, dim=-1).numpy()
        p_terms = probs[:, ACTION_DECLARE_GOOD] + probs[:, ACTION_DECLARE_DEFECT]
        acts = np.argmax(probs, axis=-1)
        is_zero = ((acts == ACTION_DECLARE_GOOD) | (acts == ACTION_DECLARE_DEFECT)).astype(np.float64)

        term_prob_all.append(float(np.mean(p_terms)))
        zero_all.append(float(np.mean(is_zero)))
        zero_norm.append(float(np.mean(is_zero[y_t == 0])))
        zero_def.append(float(np.mean(is_zero[y_t == 1])))

    ppo_diag = {
        "first_state_terminal_prob": compute_student_t_ci(term_prob_all),
        "zero_glimpse_rate_all": compute_student_t_ci(zero_all),
        "zero_glimpse_rate_normal": compute_student_t_ci(zero_norm),
        "zero_glimpse_rate_defect": compute_student_t_ci(zero_def),
    }
    print("\n=== PPO First-State Greedy Diagnostics (Clean Test 1,004, 5 seeds) ===")
    for k, v in ppo_diag.items():
        print(f"  {k:28s}: {v['mean']*100:.2f}% +/- {v['ci95']*100:.2f}%")

    # Also check Global-Only accuracy on Test 1,004
    thresh = json.load(open(logs_dir / "stage1_thresholds.json", encoding="utf-8"))
    tau_g = float(thresh["tau_global"])
    pred_g = (p_globals.squeeze(1) >= tau_g).astype(np.int64)
    acc_g = float((pred_g == y_t).mean())
    print(f"\nGlobal-Only Test Accuracy: {acc_g*100:.2f}% (tau_global={tau_g:.4f})")

    out_bundle = {
        "paired_deltas": paired_out,
        "ppo_diagnostics": ppo_diag,
        "global_only_test_accuracy": acc_g,
    }
    with open(logs_dir / "paired_ablation_stats.json", "w", encoding="utf-8") as f:
        json.dump(out_bundle, f, indent=2)
    print(f"\nSaved to {logs_dir / 'paired_ablation_stats.json'}")


if __name__ == "__main__":
    main()
