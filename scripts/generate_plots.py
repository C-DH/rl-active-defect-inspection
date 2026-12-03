"""Generate publication/PPT-ready figures (.png and .pdf) with 95% t-CI bands, trade-off plots, and trajectories."""

from __future__ import annotations

import argparse
from collections import defaultdict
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
import yaml

ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from src.dataset import GRID_COLS, GRID_ROWS, PATCH_SIZE
from src.utils.logger import ensure_dir
from src.utils.metrics import compute_student_t_ci


sns.set_theme(style="whitegrid", context="paper", font_scale=1.15)


def _read_csv_rows(path: Path) -> List[Dict[str, str]]:
    if not path.exists():
        return []
    with open(path, "r", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def _save_fig(fig: plt.Figure, out_base: Path) -> None:
    fig.tight_layout()
    fig.savefig(out_base.with_suffix(".png"), dpi=300, bbox_inches="tight")
    fig.savefig(out_base.with_suffix(".pdf"), bbox_inches="tight")
    plt.close(fig)


def plot_learning_curves(logs_dir: Path, figures_dir: Path) -> None:
    """Plot validation Macro F1 and Defect Hit Rate learning curves with 95% Student's t-CI."""
    groups = [
        (
            "DDQN-Tuned (Full: Shaped + Map, λ=0.05)",
            sorted(logs_dir.glob("train_ddqn_tuned_lam0p05_shaped_map1_seed*.csv")),
            "#0D9488",
            "-",
        ),
        (
            "DDQN-Tuned (w/o Shaping: Sparse)",
            sorted(logs_dir.glob("train_ddqn_tuned_lam0p05_sparse_map1_seed*.csv")),
            "#D97706",
            "--",
        ),
        (
            "DDQN-Tuned (w/o Spatial Map: 16ch Zero)",
            sorted(logs_dir.glob("train_ddqn_tuned_lam0p05_shaped_map0_seed*.csv")),
            "#DC2626",
            "-.",
        ),
        (
            "PPO (Shaped + Map, λ=0.03)",
            sorted(logs_dir.glob("train_ppo_lam0p03_shaped_map1_seed*.csv")),
            "#6366F1",
            ":",
        ),
    ]
    active = [(lbl, files, color, ls) for lbl, files, color, ls in groups if files]
    if not active:
        return

    fig, axes = plt.subplots(1, 2, figsize=(12.6, 4.6))
    metrics = [
        ("val_macro_f1", "Validation Macro F1", (0.45, 1.00)),
        ("val_defect_hit_rate", "Validation Defect Hit Rate", (0.00, 1.02)),
    ]

    for ax, (col, ylabel, ylim) in zip(axes, metrics):
        for label, files, color, ls in active:
            ep_map: Dict[int, List[float]] = defaultdict(list)
            for fp in files:
                for row in _read_csv_rows(fp):
                    ep_map[int(row["episode"])].append(float(row[col]))
            episodes = sorted(ep_map.keys())
            means, lows, highs = [], [], []
            for ep in episodes:
                stats = compute_student_t_ci(ep_map[ep])
                means.append(stats["mean"])
                lows.append(max(0.0, stats["mean"] - stats["ci95"]))
                highs.append(min(1.0, stats["mean"] + stats["ci95"]))
            ax.plot(episodes, means, label=label, color=color, linestyle=ls, linewidth=2.3)
            ax.fill_between(episodes, lows, highs, color=color, alpha=0.14)

        ax.set_xlabel("Training Episode")
        ax.set_ylabel(ylabel)
        ax.set_ylim(*ylim)
        ax.legend(fontsize=8.5, frameon=True, loc="lower right")
        ax.grid(True, alpha=0.35)

    fig.suptitle("Training Convergence & Component Ablation (Mean ± 95% Student's t-CI, n=5 seeds)", y=1.02, fontweight="bold")
    _save_fig(fig, figures_dir / "learning_curves")


def plot_pareto_tradeoff(logs_dir: Path, figures_dir: Path) -> None:
    """Plot Cost–Performance Trade-off zoomed into the 0–13 glimpse active regime with FullScan reference."""
    summary_rows = _read_csv_rows(logs_dir / "eval_summary_ci.csv")
    heuristic_rows = _read_csv_rows(logs_dir / "eval_heuristic_pareto.csv")
    if not summary_rows and not heuristic_rows:
        return

    fig, axes = plt.subplots(1, 2, figsize=(13.0, 5.0))

    # 1. Heuristic budget curves (Random & Saliency)
    for h_method, marker, ls, color in (
        ("Random-Glimpse", "o", "--", "#94A3B8"),
        ("Saliency-Heuristic", "s", "-.", "#2563EB"),
    ):
        by_budget: Dict[int, List[Dict[str, str]]] = defaultdict(list)
        for r in heuristic_rows:
            if r["method"] == h_method:
                by_budget[int(r["budget"])].append(r)
        if not by_budget:
            continue
        budgets = sorted(b for b in by_budget.keys() if b <= 12)
        xs_gl = [float(np.mean([float(x["avg_glimpses"]) for x in by_budget[b]])) for b in budgets]
        xs_mc = [float(np.mean([float(x["actual_macs_m"]) for x in by_budget[b]])) for b in budgets]
        ys_f1 = [float(np.mean([float(x["macro_f1"]) for x in by_budget[b]])) for b in budgets]
        ys_rc = [float(np.mean([float(x["defect_recall"]) for x in by_budget[b]])) for b in budgets]

        axes[0].plot(xs_gl, ys_f1, marker=marker, linestyle=ls, color=color, linewidth=1.8, markersize=5.5, label=f"{h_method} ({'5-seed mean, ' if h_method == 'Random-Glimpse' else ''}K=1..8)", alpha=0.9)
        axes[1].plot(xs_mc, ys_rc, marker=marker, linestyle=ls, color=color, linewidth=1.8, markersize=5.5, label=f"{h_method} ({'5-seed mean, ' if h_method == 'Random-Glimpse' else ''}K=1..8)", alpha=0.9)

    # 2. DDQN-Tuned lambda sweep (map=True, reward_mode=shaped)
    tuned_pts = [
        r
        for r in summary_rows
        if r["algo"] == "ddqn_tuned"
        and r["reward_mode"] == "shaped"
        and r["use_global_spatial_map"] == "True"
    ]
    if tuned_pts:
        tuned_pts.sort(key=lambda r: float(r["avg_glimpses_mean"]))
        xs_gl = [float(r["avg_glimpses_mean"]) for r in tuned_pts]
        xs_mc = [float(r["actual_macs_m_mean"]) for r in tuned_pts]
        ys_f1 = [float(r["macro_f1_mean"]) for r in tuned_pts]
        ys_f1_ci = [float(r["macro_f1_ci95"]) for r in tuned_pts]
        ys_rc = [float(r["defect_recall_mean"]) for r in tuned_pts]
        ys_rc_ci = [float(r["defect_recall_ci95"]) for r in tuned_pts]

        axes[0].errorbar(
            xs_gl, ys_f1, yerr=ys_f1_ci,
            marker="D", markersize=7.5, linewidth=2.4, capsize=3.5, color="#0D9488", zorder=6,
            label="DDQN-Tuned (Ours, λ={0.10, 0.05, 0.03})",
        )
        axes[1].errorbar(
            xs_mc, ys_rc, yerr=ys_rc_ci,
            marker="D", markersize=7.5, linewidth=2.4, capsize=3.5, color="#0D9488", zorder=6,
            label="DDQN-Tuned (Ours, λ={0.10, 0.05, 0.03})",
        )
        # Annotate each lambda cleanly
        offsets_f1 = {0.10: (0.18, -0.028), 0.03: (0.18, 0.014), 0.05: (0.22, -0.022)}
        offsets_rc = {0.10: (0.65, 0.025), 0.03: (-2.7, -0.042), 0.05: (0.65, 0.020)}
        for r in tuned_pts:
            lam_v = round(float(r["lambda_cost"]), 2)
            dx0, dy0 = offsets_f1.get(lam_v, (0.2, 0.01))
            dx1, dy1 = offsets_rc.get(lam_v, (0.6, 0.015))
            axes[0].annotate(
                f"λ={lam_v:.2f}",
                (float(r["avg_glimpses_mean"]), float(r["macro_f1_mean"])),
                xytext=(float(r["avg_glimpses_mean"]) + dx0, float(r["macro_f1_mean"]) + dy0),
                fontsize=8.5, fontweight="bold", color="#0F766E",
            )
            axes[1].annotate(
                f"λ={lam_v:.2f}",
                (float(r["actual_macs_m_mean"]), float(r["defect_recall_mean"])),
                xytext=(float(r["actual_macs_m_mean"]) + dx1, float(r["defect_recall_mean"]) + dy1),
                fontsize=8.5, fontweight="bold", color="#0F766E",
            )

    # 3. Single-point RL anchors: DDQN-v1 & PPO
    for algo_tag, label, marker, color in (
        ("ddqn", "DDQN-v1 (λ=0.05)", "v", "#F59E0B"),
        ("ppo", "PPO (λ=0.03)", "^", "#6366F1"),
    ):
        pts = [
            r for r in summary_rows
            if r["algo"] == algo_tag and r["reward_mode"] == "shaped" and r["use_global_spatial_map"] == "True"
        ]
        if pts:
            r = pts[0]
            axes[0].errorbar(
                [float(r["avg_glimpses_mean"])], [float(r["macro_f1_mean"])],
                yerr=[float(r["macro_f1_ci95"])],
                fmt=marker, markersize=8, capsize=3, color=color, zorder=5, label=label,
            )
            axes[1].errorbar(
                [float(r["actual_macs_m_mean"])], [float(r["defect_recall_mean"])],
                yerr=[float(r["defect_recall_ci95"])],
                fmt=marker, markersize=8, capsize=3, color=color, zorder=5, label=label,
            )

    # 4. Global-Only point & FullScan K=32 upper-bound reference line
    g_matches = [r for r in summary_rows if r["group"] == "Global-Only"]
    if g_matches:
        r = g_matches[0]
        axes[0].scatter([float(r["avg_glimpses_mean"])], [float(r["macro_f1_mean"])], marker="*", s=150, color="#DC2626", zorder=7, label="Global-Only (0 glimpse)")
        axes[1].scatter([float(r["actual_macs_m_mean"])], [float(r["defect_recall_mean"])], marker="*", s=150, color="#DC2626", zorder=7, label="Global-Only (1.43M MACs)")

    f_matches = [r for r in summary_rows if r["group"] == "FullScanBaseline (K=32)"]
    if f_matches:
        r = f_matches[0]
        f1_full = float(r["macro_f1_mean"])
        rc_full = float(r["defect_recall_mean"])
        mc_full = float(r["actual_macs_m_mean"])
        axes[0].axhline(f1_full, color="#0F172A", linestyle=":", linewidth=1.8, label=f"FullScan K=32 Ref (F1={f1_full:.4f} @ 32 gl.)")
        axes[1].axhline(rc_full, color="#0F172A", linestyle=":", linewidth=1.8, label=f"FullScan K=32 Ref (Rec={rc_full:.4f} @ {mc_full:.1f}M)")

    axes[0].set_xlim(-0.4, 8.8)
    axes[0].set_ylim(0.50, 0.93)
    axes[0].set_xlabel("Average Glimpses per Image (Zoomed: 0–8 Active Regime)")
    axes[0].set_ylabel("Test Macro F1")
    axes[0].set_title("Macro F1 vs. Glimpse Cost")
    axes[0].legend(fontsize=7.6, frameon=True, loc="lower right")
    axes[0].grid(True, alpha=0.35)

    axes[1].set_xlim(-0.8, 24.5)
    axes[1].set_ylim(0.02, 0.84)
    axes[1].set_xlabel("Actual Compute Cost (M MACs / Image, Zoomed: 0–24M)")
    axes[1].set_ylabel("Defect Recall (Sensitivity)")
    axes[1].set_title("Defect Recall vs. Actual MACs")
    axes[1].legend(fontsize=7.6, frameon=True, loc="lower right")
    axes[1].grid(True, alpha=0.35)

    fig.suptitle("Cost–Performance Trade-off on KolektorSDD2 Test (n=1,004; RL Series: Mean ± 95% t-CI)", y=1.02, fontweight="bold")
    _save_fig(fig, figures_dir / "pareto_tradeoff")


def plot_ablation_bars(logs_dir: Path, figures_dir: Path) -> None:
    """Plot Exp 3 Ablation comparison bars anchored on DDQN-Tuned (λ=0.05)."""
    summary_rows = _read_csv_rows(logs_dir / "eval_summary_ci.csv")
    if not summary_rows:
        return

    order_specs = [
        ("DDQN-Tuned (lam=0.05, shaped, map=on, p=0.22, fp=-1.5)", "DDQN-Tuned\nFull (Shaped + Map)\n[1.96 gl. | 11.9M]"),
        ("DDQN-Tuned (lam=0.05, sparse, map=on, p=0.22, fp=-1.5)", "w/o Shaping\n(Sparse, β=0)\n[0.73 gl. | 6.4M]"),
        ("DDQN-Tuned (lam=0.05, shaped, map=off, p=0.22, fp=-1.5)", "w/o Spatial Map\n(16ch Zero-masked)\n[3.96 gl. | 20.9M]"),
    ]
    row_by_group = {r["group"]: r for r in summary_rows}
    per_run_rows = _read_csv_rows(logs_dir / "eval_per_run.csv")
    per_run_by_group: Dict[str, List[Dict[str, str]]] = defaultdict(list)
    for r in per_run_rows:
        per_run_by_group[r["group"]].append(r)

    candidates = [(g, label, row_by_group[g]) for g, label in order_specs if g in row_by_group]
    if not candidates:
        return

    group_keys = [c[0] for c in candidates]
    labels = [c[1] for c in candidates]
    rows = [c[2] for c in candidates]
    x = np.arange(len(labels))
    width = 0.20

    metric_specs = [
        ("macro_f1", "Macro F1", "#0F172A"),
        ("defect_recall", "Defect Recall", "#2563EB"),
        ("defect_hit_rate", "Defect Hit Rate", "#0D9488"),
        ("first_glimpse_hit_rate", "First-Glimpse Hit", "#D97706"),
    ]
    offsets = [-1.5 * width, -0.5 * width, 0.5 * width, 1.5 * width]

    fig, ax = plt.subplots(figsize=(10.2, 4.9))
    for offset, (key, title, color) in zip(offsets, metric_specs):
        means: List[float] = []
        cis: List[float] = []
        for g_key, r in zip(group_keys, rows):
            if per_run_by_group.get(g_key):
                st = compute_student_t_ci([float(x[key]) for x in per_run_by_group[g_key]])
                means.append(st["mean"])
                cis.append(st["ci95"])
            else:
                means.append(float(r[f"{key}_mean"]))
                cis.append(float(r[f"{key}_ci95"]))
        bars = ax.bar(x + offset, means, width, yerr=cis, capsize=3, label=title, color=color, alpha=0.9)
        for bar, m_val, ci_val in zip(bars, means, cis):
            ax.text(
                bar.get_x() + bar.get_width() / 2.0,
                m_val + ci_val + 0.015,
                f"{m_val:.3f}",
                ha="center", va="bottom", fontsize=7.8, fontweight="bold", color="#1E293B",
            )

    ax.set_xticks(x)
    ax.set_xticklabels(labels, fontsize=9.5, fontweight="bold")
    ax.set_ylim(0.0, 1.05)
    ax.set_ylabel("Test Score (Mean ± 95% Student's t-CI, n=5 seeds)")
    ax.set_title("Exp 3: Reward Shaping & 16ch Global Spatial Guidance Map Ablation (DDQN-Tuned λ=0.05)", fontweight="bold")
    ax.legend(frameon=True, ncol=4, loc="upper right", fontsize=8.5)
    ax.grid(True, axis="y", alpha=0.35)
    _save_fig(fig, figures_dir / "ablation_bars")


def plot_trajectory_examples(
    logs_dir: Path,
    processed_dir: Path,
    figures_dir: Path,
    max_examples: int = 4,
) -> None:
    """Visualize step-by-step patch glimpse trajectories overlaid on defective test images and GT masks."""
    traj_file = logs_dir / "test_trajectories.json"
    test_file = processed_dir / "test_split.pt"
    if not traj_file.exists() or not test_file.exists():
        return

    with open(traj_file, "r", encoding="utf-8") as f:
        traj_dict = json.load(f)
    if not traj_dict:
        return

    # Prefer main model: DDQN-Tuned (lam=0.05, seed=42), then lam=0.03, then any available
    preferred_keys = [
        "ddqn_tuned_lam0.05_seed42",
        "ddqn_tuned_lam0.03_seed42",
        "ddqn_v1_lam0.05_seed42",
    ]
    key = next((k for k in preferred_keys if k in traj_dict), next(iter(traj_dict.keys())))
    records = traj_dict[key]

    # Pick diverse TP successes with actual patch hits (e.g. 1-step, 2-step, 3-5 step) + 1 FN failure
    tp_hits = [r for r in records if int(r["pred_label"]) == 1 and int(r["has_hit_defect"]) == 1 and len(r["glimpse_history"]) >= 1]
    tp_any = [r for r in records if int(r["pred_label"]) == 1 and len(r["glimpse_history"]) >= 1]
    failures = [r for r in records if int(r["pred_label"]) == 0 and len(r["glimpse_history"]) >= 1]
    if not failures:
        failures = [r for r in records if int(r["pred_label"]) == 0]

    chosen: List[Tuple[str, Dict[str, Any]]] = []
    used_ids = set()
    # Try to pick a 1-step hit, a 2-step hit, and a 3-5 step hit for clear qualitative diversity
    for target_range in ((1, 1), (2, 2), (3, 5)):
        cand = next(
            (r for r in tp_hits if target_range[0] <= len(r["glimpse_history"]) <= target_range[1] and r["sample_id"] not in used_ids),
            None,
        )
        if cand is not None:
            chosen.append(("Success (TP)", cand))
            used_ids.add(cand["sample_id"])
    for item in tp_hits + tp_any:
        if len(chosen) >= max(1, max_examples - 1):
            break
        if item["sample_id"] not in used_ids:
            chosen.append(("Success (TP)", item))
            used_ids.add(item["sample_id"])
    for item in failures:
        if len(chosen) >= max_examples:
            break
        if item["sample_id"] not in used_ids:
            chosen.append(("Failure (FN)", item))
            used_ids.add(item["sample_id"])

    test_data = torch.load(test_file, map_location="cpu", weights_only=False)
    n_cols = len(chosen)
    fig, axes = plt.subplots(1, n_cols, figsize=(3.6 * n_cols, 6.4))
    if n_cols == 1:
        axes = [axes]

    summary_manifest = []
    for ax, (tag, rec) in zip(axes, chosen):
        idx = int(rec["sample_index"])
        img_np = test_data["img_hr"][idx].permute(1, 2, 0).numpy()
        mask_np = test_data["mask_hr"][idx].numpy()

        ax.imshow(img_np)
        rgba_mask = np.zeros((*mask_np.shape, 4), dtype=np.float32)
        rgba_mask[..., 0] = 1.0
        rgba_mask[..., 3] = (mask_np > 0).astype(np.float32) * 0.48
        ax.imshow(rgba_mask)

        for r in range(1, GRID_ROWS):
            ax.axhline(r * PATCH_SIZE, color="white", alpha=0.25, linewidth=0.6)
        for c in range(1, GRID_COLS):
            ax.axvline(c * PATCH_SIZE, color="white", alpha=0.25, linewidth=0.6)

        history = rec["glimpse_history"]
        for step_idx, (r, c) in enumerate(history, start=1):
            rect = patches.Rectangle(
                (c * PATCH_SIZE + 1, r * PATCH_SIZE + 1),
                PATCH_SIZE - 2,
                PATCH_SIZE - 2,
                linewidth=2.2,
                edgecolor="lime" if step_idx == 1 else "cyan",
                facecolor="none",
            )
            ax.add_patch(rect)
            ax.text(
                c * PATCH_SIZE + 6,
                r * PATCH_SIZE + 18,
                str(step_idx),
                color="yellow",
                fontsize=10,
                fontweight="bold",
                bbox=dict(boxstyle="round,pad=0.15", facecolor="black", alpha=0.75),
            )

        decision_str = "DECLARE_DEFECT" if int(rec["pred_label"]) == 1 else "DECLARE_GOOD"
        title_color = "#0F766E" if "Success" in tag else "#B91C1C"
        ax.set_title(
            f"{tag}\nID={rec['sample_id']}\nSteps={len(history)} -> {decision_str}",
            fontsize=9.2, fontweight="bold", color=title_color,
        )
        ax.axis("off")
        summary_manifest.append(
            {"tag": tag, "sample_id": rec["sample_id"], "steps": len(history), "decision": decision_str, "hit": int(rec["has_hit_defect"])}
        )

    fig.suptitle(f"Qualitative Active Gaze Trajectories ({key})", y=0.99, fontweight="bold")
    _save_fig(fig, figures_dir / "trajectory_examples")
    with open(logs_dir / "trajectory_examples_manifest.json", "w", encoding="utf-8") as f:
        json.dump({"model_key": key, "examples": summary_manifest}, f, indent=2)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Generate all PPT figures from experiment logs.")
    parser.add_argument("--config", type=str, default="configs/default.yaml")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    with open(args.config, "r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)

    logs_dir = Path(cfg["paths"]["logs_dir"])
    proc_dir = Path(cfg["data"]["processed_dir"])
    figures_dir = ensure_dir(cfg["paths"]["figures_dir"])

    plot_learning_curves(logs_dir, figures_dir)
    plot_pareto_tradeoff(logs_dir, figures_dir)
    plot_ablation_bars(logs_dir, figures_dir)
    plot_trajectory_examples(logs_dir, proc_dir, figures_dir)
    print(f"Figures saved to {figures_dir}/")


if __name__ == "__main__":
    main()
