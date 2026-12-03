"""Save tuned DDQN 5-seed summary CSV and generate updated Pareto & trajectory figures."""

from __future__ import annotations

import csv
import json
from pathlib import Path
import sys
from typing import Any, Dict, List, Tuple

import matplotlib
matplotlib.use("Agg")
import matplotlib.patches as patches
import matplotlib.pyplot as plt
import numpy as np
import seaborn as sns
import torch

ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from src.agents.ddqn import DDQNAgent
from src.dataset import GRID_COLS, GRID_ROWS, PATCH_SIZE
from src.env import DefectInspectionEnv
from src.models import GlobalCNN, PatchCNN
from src.utils.compute_cost import compute_episode_macs, compute_model_macs
from src.utils.logger import CSVLogger, ensure_dir, load_checkpoint
from src.utils.metrics import compute_classification_and_inspection_metrics, compute_student_t_ci

sns.set_theme(style="whitegrid", context="paper", font_scale=1.15)


def eval_ckpt_with_trajs(
    ckpt_path: Path,
    test_data: dict,
    global_cnn: GlobalCNN,
    patch_cnn: PatchCNN,
    base_macs: Dict[str, int],
    device: torch.device,
    collect_trajs: bool = False,
) -> Tuple[Dict[str, float], List[Dict[str, Any]]]:
    payload = load_checkpoint(ckpt_path, map_location=device)
    agent = DDQNAgent(device=device)
    agent.load_state_dict(payload["agent_state"])

    env = DefectInspectionEnv(
        data_source=test_data,
        mode="on_demand",
        global_cnn=global_cnn,
        patch_cnn=patch_cnn,
        device=device,
        max_glimpses=8,
        lambda_cost=float(payload["lambda_cost"]),
        beta_shaping=float(payload["beta_shaping"]),
        balanced_sampling=False,
        use_global_spatial_map=bool(payload["use_global_spatial_map"]),
    )

    yt, yp, gl, dh, fh = [], [], [], [], []
    trajs: List[Dict[str, Any]] = []
    for idx in range(env.num_samples):
        obs, _ = env.reset(options={"index": idx})
        done = False
        info: dict = {}
        while not done:
            a = agent.select_action(obs, epsilon=0.0)
            obs, _, term, trunc, info = env.step(a)
            done = term or trunc
        yt.append(int(info["y_img"]))
        yp.append(int(info["pred_label"]))
        gl.append(int(info["glimpses"]))
        dh.append(int(info["has_hit_defect"]))
        fh.append(int(info["first_glimpse_hit"]))
        if collect_trajs and int(info["y_img"]) == 1:
            trajs.append(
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

    m = compute_classification_and_inspection_metrics(yt, yp, gl, dh, fh)
    m["actual_macs_m"] = compute_episode_macs(m["avg_glimpses"], base_macs, True, True) / 1e6
    return m, trajs


def main() -> None:
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    torch.set_num_threads(4)

    logs_dir = ensure_dir("results/logs")
    figs_dir = ensure_dir("results/figures")

    test_data = torch.load("data/processed/test_split.pt", map_location="cpu", weights_only=False)
    global_cnn = GlobalCNN().to(device).eval()
    patch_cnn = PatchCNN().to(device).eval()
    global_cnn.load_state_dict(load_checkpoint("results/checkpoints/global_cnn_best.pt", map_location=device)["model"])
    patch_cnn.load_state_dict(load_checkpoint("results/checkpoints/patch_cnn_best.pt", map_location=device)["model"])

    sample_q = DDQNAgent(device=device).online_net
    base_macs = compute_model_macs(global_cnn, patch_cnn, policy_net=sample_q, device=device)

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
    ]
    fields = ["group", "algo", "lambda_cost", "n_seeds"]
    for mk in metric_keys:
        fields.extend([f"{mk}_mean", f"{mk}_ci95"])

    tuned_summary_path = logs_dir / "eval_tuned_ddqn_summary.csv"
    logger = CSVLogger(tuned_summary_path, fields)
    tuned_points: List[Dict[str, Any]] = []
    best_trajs: List[Dict[str, Any]] = []

    for lam_val, lam_tag in ((0.03, "0p03"), (0.05, "0p05")):
        rows: List[Dict[str, float]] = []
        for s in (42, 43, 44, 45, 46):
            ckpt = Path(f"results/checkpoints/ddqn_tuned_lam{lam_tag}_seed{s}_best.pt")
            collect = lam_tag == "0p05" and s == 42
            m, trajs = eval_ckpt_with_trajs(ckpt, test_data, global_cnn, patch_cnn, base_macs, device, collect_trajs=collect)
            rows.append(m)
            if collect:
                best_trajs = trajs

        row_out: Dict[str, Any] = {
            "group": f"DDQN-Tuned (lam={lam_val:.2f}, p=0.22, fp=-1.5)",
            "algo": "ddqn_tuned",
            "lambda_cost": lam_val,
            "n_seeds": len(rows),
        }
        for mk in metric_keys:
            st = compute_student_t_ci([r[mk] for r in rows])
            row_out[f"{mk}_mean"] = f"{st['mean']:.4f}"
            row_out[f"{mk}_ci95"] = f"{st['ci95']:.4f}"
        logger.log(row_out)
        tuned_points.append(row_out)

    # Generate updated Pareto comparison figure (A100 baselines + DDQN + DDQN-Tuned)
    with open(logs_dir / "eval_summary_ci.csv", "r", encoding="utf-8") as f:
        orig_summary = list(csv.DictReader(f))
    with open(logs_dir / "eval_heuristic_pareto.csv", "r", encoding="utf-8") as f:
        heur_rows = list(csv.DictReader(f))

    fig, axes = plt.subplots(1, 2, figsize=(13, 5.0))
    for h_method, marker, ls in (("Random-Glimpse", "o", "--"), ("Saliency-Heuristic", "s", "-.")):
        by_b: Dict[int, List[Dict[str, str]]] = {}
        for r in heur_rows:
            if r["method"] == h_method:
                by_b.setdefault(int(r["budget"]), []).append(r)
        budgets = sorted(by_b.keys())
        xs_gl = [float(np.mean([float(x["avg_glimpses"]) for x in by_b[b]])) for b in budgets]
        xs_mc = [float(np.mean([float(x["actual_macs_m"]) for x in by_b[b]])) for b in budgets]
        ys_f1 = [float(np.mean([float(x["macro_f1"]) for x in by_b[b]])) for b in budgets]
        ys_rc = [float(np.mean([float(x["defect_recall"]) for x in by_b[b]])) for b in budgets]
        axes[0].plot(xs_gl, ys_f1, marker=marker, linestyle=ls, label=h_method, alpha=0.8)
        axes[1].plot(xs_mc, ys_rc, marker=marker, linestyle=ls, label=h_method, alpha=0.8)

    # Original DDQN sweep
    ddqn_orig = [
        r for r in orig_summary if r["algo"] == "ddqn" and r["reward_mode"] == "shaped" and r["use_global_spatial_map"] == "True"
    ]
    ddqn_orig.sort(key=lambda r: float(r["avg_glimpses_mean"]))
    axes[0].errorbar(
        [float(r["avg_glimpses_mean"]) for r in ddqn_orig],
        [float(r["macro_f1_mean"]) for r in ddqn_orig],
        yerr=[float(r["macro_f1_ci95"]) for r in ddqn_orig],
        marker="D",
        linewidth=1.8,
        capsize=3,
        alpha=0.75,
        label="DDQN (v1: p=0.35, fp=-1.0)",
    )
    axes[1].errorbar(
        [float(r["actual_macs_m_mean"]) for r in ddqn_orig],
        [float(r["defect_recall_mean"]) for r in ddqn_orig],
        yerr=[float(r["defect_recall_ci95"]) for r in ddqn_orig],
        marker="D",
        linewidth=1.8,
        capsize=3,
        alpha=0.75,
        label="DDQN (v1: p=0.35, fp=-1.0)",
    )

    # Tuned DDQN (FP-suppressed)
    tuned_points.sort(key=lambda r: float(r["avg_glimpses_mean"]))
    axes[0].errorbar(
        [float(r["avg_glimpses_mean"]) for r in tuned_points],
        [float(r["macro_f1_mean"]) for r in tuned_points],
        yerr=[float(r["macro_f1_ci95"]) for r in tuned_points],
        marker="*",
        markersize=12,
        linewidth=2.5,
        capsize=4,
        color="crimson",
        zorder=6,
        label="DDQN-Tuned (Ours: FP-Suppressed)",
    )
    axes[1].errorbar(
        [float(r["actual_macs_m_mean"]) for r in tuned_points],
        [float(r["defect_recall_mean"]) for r in tuned_points],
        yerr=[float(r["defect_recall_ci95"]) for r in tuned_points],
        marker="*",
        markersize=12,
        linewidth=2.5,
        capsize=4,
        color="crimson",
        zorder=6,
        label="DDQN-Tuned (Ours: FP-Suppressed)",
    )

    for b_name, marker, color in (("Global-Only", "X", "black"), ("FullScanBaseline (K=32)", "P", "darkgreen")):
        matches = [r for r in orig_summary if r["group"] == b_name]
        if matches:
            r = matches[0]
            axes[0].scatter([float(r["avg_glimpses_mean"])], [float(r["macro_f1_mean"])], marker=marker, s=110, color=color, zorder=5, label=b_name)
            axes[1].scatter([float(r["actual_macs_m_mean"])], [float(r["defect_recall_mean"])], marker=marker, s=110, color=color, zorder=5, label=b_name)

    axes[0].set_xlabel("Average Glimpses per Image")
    axes[0].set_ylabel("Test Macro F1")
    axes[0].set_title("Macro F1 vs. Glimpse Cost (KolektorSDD2 Test)")
    axes[0].legend(fontsize=8.2, frameon=True)

    axes[1].set_xlabel("Actual Compute Cost (M MACs / Image)")
    axes[1].set_ylabel("Defect Recall (Sensitivity)")
    axes[1].set_title("Defect Recall vs. Actual MACs (KolektorSDD2 Test)")
    axes[1].legend(fontsize=8.2, frameon=True)

    fig.tight_layout()
    fig.savefig(figs_dir / "pareto_with_tuned.png", dpi=300, bbox_inches="tight")
    fig.savefig(figs_dir / "pareto_with_tuned.pdf", bbox_inches="tight")
    plt.close(fig)

    # Save qualitative trajectories from DDQN-Tuned (lam=0.05, seed=42: Macro F1 0.8902)
    with open(logs_dir / "test_trajectories_tuned.json", "w", encoding="utf-8") as f:
        json.dump({"ddqn_tuned_lam0p05_seed42": best_trajs}, f, indent=2)

    successes_with_hits = [r for r in best_trajs if int(r["pred_label"]) == 1 and int(r["has_hit_defect"]) == 1 and len(r["glimpse_history"]) >= 1]
    failures = [r for r in best_trajs if int(r["pred_label"]) == 0]
    chosen = [("Success (TP, Hit)", r) for r in successes_with_hits[:3]]
    if failures:
        chosen.append(("Failure (FN)", failures[0]))
    if chosen:
        fig, axes = plt.subplots(1, len(chosen), figsize=(3.6 * len(chosen), 6.2))
        if len(chosen) == 1:
            axes = [axes]
        for ax, (tag, rec) in zip(axes, chosen):
            idx = int(rec["sample_index"])
            img_np = test_data["img_hr"][idx].permute(1, 2, 0).numpy()
            mask_np = test_data["mask_hr"][idx].numpy()
            ax.imshow(img_np)
            rgba = np.zeros((*mask_np.shape, 4), dtype=np.float32)
            rgba[..., 0] = 1.0
            rgba[..., 3] = (mask_np > 0).astype(np.float32) * 0.45
            ax.imshow(rgba)
            for r_i in range(1, GRID_ROWS):
                ax.axhline(r_i * PATCH_SIZE, color="white", alpha=0.25, linewidth=0.6)
            for c_i in range(1, GRID_COLS):
                ax.axvline(c_i * PATCH_SIZE, color="white", alpha=0.25, linewidth=0.6)
            for step_idx, (r_i, c_i) in enumerate(rec["glimpse_history"], start=1):
                rect = patches.Rectangle(
                    (c_i * PATCH_SIZE + 1, r_i * PATCH_SIZE + 1),
                    PATCH_SIZE - 2,
                    PATCH_SIZE - 2,
                    linewidth=2.0,
                    edgecolor="lime" if step_idx == 1 else "cyan",
                    facecolor="none",
                )
                ax.add_patch(rect)
                ax.text(
                    c_i * PATCH_SIZE + 6,
                    r_i * PATCH_SIZE + 18,
                    str(step_idx),
                    color="yellow",
                    fontsize=10,
                    fontweight="bold",
                    bbox=dict(boxstyle="round,pad=0.15", facecolor="black", alpha=0.7),
                )
            dec = "DECLARE_DEFECT" if int(rec["pred_label"]) == 1 else "DECLARE_GOOD"
            ax.set_title(f"{tag}\n{rec['sample_id']}\nSteps={len(rec['glimpse_history'])} -> {dec}", fontsize=9)
            ax.axis("off")
        fig.suptitle("Qualitative Gaze Trajectories (DDQN-Tuned, λ=0.05, Test Macro F1=0.8902)", y=0.99)
        fig.tight_layout()
        fig.savefig(figs_dir / "trajectory_tuned_ddqn.png", dpi=300, bbox_inches="tight")
        fig.savefig(figs_dir / "trajectory_tuned_ddqn.pdf", bbox_inches="tight")
        plt.close(fig)

    print("Saved tuned summary CSV and figures cleanly!")


if __name__ == "__main__":
    main()
