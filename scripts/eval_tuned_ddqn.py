"""Evaluate FP-suppressed tuned DDQN checkpoints on the held-out KolektorSDD2 test set (On-Demand)."""

from __future__ import annotations

import argparse
from pathlib import Path
import sys
from typing import Dict, List

import torch

ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from src.agents.ddqn import DDQNAgent
from src.env import DefectInspectionEnv
from src.models import GlobalCNN, PatchCNN
from src.utils.compute_cost import compute_episode_macs, compute_model_macs
from src.utils.logger import load_checkpoint
from src.utils.metrics import compute_classification_and_inspection_metrics, compute_student_t_ci


def eval_checkpoint(
    ckpt_path: Path,
    test_data: dict,
    global_cnn: GlobalCNN,
    patch_cnn: PatchCNN,
    base_macs: Dict[str, int],
    device: torch.device,
) -> Dict[str, float]:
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

    yt: List[int] = []
    yp: List[int] = []
    gl: List[int] = []
    dh: List[int] = []
    fh: List[int] = []
    for idx in range(env.num_samples):
        obs, _ = env.reset(options={"index": idx})
        done = False
        info: dict = {}
        while not done:
            action = agent.select_action(obs, epsilon=0.0)
            obs, _, term, trunc, info = env.step(action)
            done = term or trunc
        yt.append(int(info["y_img"]))
        yp.append(int(info["pred_label"]))
        gl.append(int(info["glimpses"]))
        dh.append(int(info["has_hit_defect"]))
        fh.append(int(info["first_glimpse_hit"]))

    m = compute_classification_and_inspection_metrics(yt, yp, gl, dh, fh)
    m["actual_macs_m"] = compute_episode_macs(m["avg_glimpses"], base_macs, True, True) / 1e6
    return m


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--lambdas", nargs="+", default=["0p03", "0p05"])
    parser.add_argument("--seeds", nargs="+", type=int, default=[42, 43, 44, 45, 46])
    args = parser.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    torch.set_num_threads(4)

    test_data = torch.load("data/processed/test_split.pt", map_location="cpu", weights_only=False)
    global_cnn = GlobalCNN().to(device).eval()
    patch_cnn = PatchCNN().to(device).eval()
    global_cnn.load_state_dict(load_checkpoint("results/checkpoints/global_cnn_best.pt", map_location=device)["model"])
    patch_cnn.load_state_dict(load_checkpoint("results/checkpoints/patch_cnn_best.pt", map_location=device)["model"])

    sample_q = DDQNAgent(device=device).online_net
    base_macs = compute_model_macs(global_cnn, patch_cnn, policy_net=sample_q, device=device)

    for lam_tag in args.lambdas:
        rows: List[Dict[str, float]] = []
        print(f"\n=== DDQN-Tuned (lam={lam_tag.replace('p', '.')}) ===")
        for s in args.seeds:
            ckpt = Path(f"results/checkpoints/ddqn_tuned_lam{lam_tag}_seed{s}_best.pt")
            if not ckpt.exists():
                print(f"  seed={s}: [missing {ckpt}]")
                continue
            m = eval_checkpoint(ckpt, test_data, global_cnn, patch_cnn, base_macs, device)
            rows.append(m)
            print(
                f"  seed={s}: MacroF1={m['macro_f1']:.4f} | Recall={m['defect_recall']:.4f} | "
                f"Prec={m['precision']:.4f} | FPR={m['fpr']:.4f} | BalAcc={m['balanced_accuracy']:.4f} | "
                f"Hit={m['defect_hit_rate']:.4f} | 1stHit={m['first_glimpse_hit_rate']:.4f} | "
                f"Glimpses={m['avg_glimpses']:.2f} (good={m['avg_glimpses_good']:.2f}, def={m['avg_glimpses_defect']:.2f}) | "
                f"MACs={m['actual_macs_m']:.2f}M"
            )
        if rows:
            print(f"--- Summary (n={len(rows)}, mean +/- 95% t-CI) ---")
            for k in (
                "macro_f1",
                "defect_recall",
                "precision",
                "fpr",
                "balanced_accuracy",
                "defect_hit_rate",
                "first_glimpse_hit_rate",
                "avg_glimpses",
                "avg_glimpses_good",
                "avg_glimpses_defect",
                "actual_macs_m",
            ):
                st = compute_student_t_ci([r[k] for r in rows])
                print(f"  {k:24s}: {st['mean']:.4f} +/- {st['ci95']:.4f}")


if __name__ == "__main__":
    main()
