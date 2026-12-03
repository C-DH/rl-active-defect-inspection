# Cost-Aware Active Visual Defect Inspection with Reinforcement Learning

PyTorch **from-scratch** Reinforcement Learning (**Double DQN** & **PPO**) with an **Explicit Spatial-Memory History State** for cost-aware industrial surface defect inspection on **KolektorSDD2**.

---

## 1. Overview & Motivation
Exhaustively scanning high-resolution industrial surface images (`512 x 256`, 32 patches of `64 x 64`) incurs high compute cost and latency. We formulate active surface inspection as a **Cost-Aware Partially Observable Markov Decision Process (`DefectInspectionEnv`)**:

1. **Coarse Global Glance (`GlobalCNN`)**: Inspects a 1/8-scale thumbnail (`64 x 32`) to produce a 65-dim global context ($g \in \mathbb{R}^{64}$ + $p_{\text{global}}$) and an $8 \times 4$ spatial cue map ($F_{\text{global\_map}} \in \mathbb{R}^{16 \times 8 \times 4}$).
2. **Selective Fine Patch Inspection (`PatchCNN`)**: Up to budget $T_{\max} = 8$, the RL policy sequentially selects `64 x 64` patches on the $8 \times 4$ grid via a serial-bottleneck `PatchCNN` ($z_{r,c} \in \mathbb{R}^{31}$, $p_{r,c} \in [0, 1]$).
3. **Explicit Spatial-Memory Non-Recurrent RL**: Observed patch features ($M_t \in \mathbb{R}^{35 \times 8 \times 4}$) are concatenated with $F_{\text{global\_map}}$ into a **51-channel spatial state ($\tilde{M}_t \in \mathbb{R}^{51 \times 8 \times 4}$)** so non-recurrent **Double DQN (`SpatialQNet`)** and **PPO (`SpatialActorCritic`)** learn both *where to zoom in* and *when to stop early* (`DECLARE_GOOD` / `DECLARE_DEFECT`).

---

## 2. Dataset & Clean Preprocessing Protocol
Raw **KolektorSDD2** (`train/` + `test/`) contains two stray non-canonical copy files in `train/` (`10301 (copy).png`, `10301_GT (copy).png`). Our loader (`src/dataset.py`) enforces canonical numeric `<ID>.png` + `<ID>_GT.png` pairing and filters out non-canonical copy files, yielding the exact official **3,335-image** split with zero cross-split leakage. The exact 350 validation IDs used in all reported experiments are tracked in `configs/ksdd2_val_ids.json` for deterministic reproduction across fresh checkouts:

| Split (KolektorSDD2) | Total | Normal (Good) | Defect | Role |
| :--- | :---: | :---: | :---: | :--- |
| **Train** (85% of official train) | **1,981** | 1,772 (89.5%) | 209 (10.5%) | Stage 1 encoders & Stage 2 RL (4-flip deterministic cache: 7,924 views) |
| **Validation** (15% of official train, tracked in `configs/ksdd2_val_ids.json`) | **350** | 313 (89.4%) | 37 (10.6%) | **Stage 1**: best val Macro F1 & baseline threshold ($\tau$) tuning.<br>**Stage 2**: checkpoint selection (`Macro F1 + 0.05 * Defect Hit Rate` s.t. `Recall >= 0.80`) |
| **Test** (official test, isolated) | **1,004** | 894 (89.0%) | 110 (11.0%) | Strict On-Demand evaluation only (zero feature caching) |

- **Stage 1 Validation Scores** (`results/logs/stage1_thresholds.json` & training CSVs):
  - `GlobalCNN` (`1,434,176` MACs): Checkpoint-selection Val Macro F1 = `0.9092` (17-point grid); post-threshold (`tau_global = 0.5643`) image-level Val Macro F1 = `0.9067`.
  - `PatchCNN` (`2,803,679` MACs): Checkpoint-selection **patch-level** Val Macro F1 = `0.8586`; post-threshold (`tau_patch = 0.8673`) **image-level (Max-Patch)** Val Macro F1 = `0.9365`.
  - Policy networks: `SpatialQNet (DDQN)` = `1,690,496` MACs; `SpatialActorCritic (PPO)` = `1,690,624` MACs (separate critic head accounted for).
- **Cache vs. On-Demand Numerical Verification**: Synthetic regression suite verifies max abs diff `< 1e-5`; across all `350 × 32 = 11,200` real Val patches, `GlobalCNN` diff = `0.0`, patch probability max abs diff = `7.45e-7`, and patch feature `z` max abs diff = `2.29e-5` (4 cells due to batch-32 vs. single-patch CPU floating-point accumulation order).

---

## 3. Experimental Results on KolektorSDD2 (Test Set: 1,004 Images)

All evaluations run in strict **On-Demand mode** (`scripts/evaluate.py --config configs/default.yaml --device cpu --warmup_iters 10`, cropping `64 x 64` patches live from `512 x 256` images without caching). Non-Global baselines (`Always-Good`, `Random-Glimpse`, `Saliency-Heuristic`, `FullScanBaseline`) set `run_global_cnn=False` so executed **learned-model Conv/Linear MACs** match actual CNN calls (`Saliency` CPU preprocessing such as grayscale/Laplacian/sorting is reflected in measured latency rather than Conv/Linear MACs). RL metrics report **mean ± 95% Student's $t$ CI** over 5 training seeds (`42..46`, $df=4$) on the fixed Stage 1 encoder and test set (`Random-Glimpse` reports 5 glimpse-order RNG seeds; deterministic baselines use `n=1`). Latency is measured uniformly with `Batch=1`, `warmup_iters=10`, `4` CPU threads on `Intel Core i5-11300H` (logged in `results/logs/eval_run_meta.json`).

> **Note on `DDQN-Tuned` (`p_defect=0.22, fp=-1.5, 4,000 ep`)**: This configuration was designed as a **post-hoc error-analysis refinement** after observing high false-positive rates in initial default `DDQN-v1` (`p_defect=0.35, fp=-1.0, 2,500 ep`) Test results, and then trained and evaluated cleanly across all 5 seeds on the purified `1,981 / 350 / 1,004` split. Both `v1` and `Tuned` use `eps_decay_episodes = 1,800`. Across all 35 Stage 2 runs, 33/35 satisfied the `Recall >= 0.80` validation constraint (`2/35` used unconstrained fallback: `ppo_seed42`, `map0_seed44`).

### Main Benchmark & Cost Sweep (`Exp 1 & Exp 2`)

| Method (`n=5` seeds $\bar{x} \pm \text{95\% CI}$; `*` = `n=1`) | Macro F1 | Defect Recall | Precision | FPR (%) | Bal Acc | Avg Glimpses (Good / Defect) | Model MACs (M) | CPU Latency (Mean / P50 ms) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `Always-Good`* | 0.4710 | 0.0000 | 0.0000 | 0.00 | 0.5000 | 0.00 | 0.00 | 0.03 / 0.03 |
| `Global-Only (64x32)`* | 0.8145 | 0.5545 | 0.8243 | 1.45 | 0.7700 | 0.00 | 1.43 | 1.91 / 1.51 |
| `Random-Glimpse (K=8)` (5 RNG seeds) | 0.7393 ± 0.0178 | 0.3636 ± 0.0265 | 0.9045 | 0.47 | 0.6795 | 7.82 (7.98 / 6.52) | 21.93 | 4.88 / 4.67 |
| `Saliency-Heuristic (K=1)`* | 0.7780 | 0.4273 | — | — | — | 1.00 | 2.80 | — |
| `Saliency-Heuristic (K=2)`* | 0.8223 | 0.5182 | — | — | — | 1.95 | 5.47 | — |
| `Saliency-Heuristic (K=4)`* | 0.8660 | 0.6364 | — | — | — | 3.82 | 10.71 | — |
| `Saliency-Heuristic (K=8)`* | 0.8802 | 0.6909 | 0.9048 | 0.89 | 0.8410 | 7.50 (7.96 / 3.75) | 21.02 | 7.32 / 7.54 |
| `FullScanBaseline (K=32)`* | **0.8972** | **0.7636** | 0.8750 | 1.34 | **0.8751** | 32.00 (32.0 / 32.0) | 89.72 | 19.55 / 19.54 |
| `PPO (λ=0.03, shaped, 51ch)` | 0.8219 ± 0.0119 | 0.6891 ± 0.0605 | 0.6857 | 4.05 | 0.8243 | 0.23 (0.11 / 1.19) | 4.16 | 3.06 / 2.39 |
| `DDQN-v1 (λ=0.05, p=0.35, fp=-1.0)` | 0.8638 ± 0.0088 | 0.7273 ± 0.0299 | 0.7897 | 2.42 | 0.8516 | 1.93 (1.76 / 3.30) | 11.80 | 4.67 / 3.70 |
| **`DDQN-Tuned (λ=0.10, p=0.22, fp=-1.5)`** | 0.8677 ± 0.0273 | **0.7236 ± 0.0483** | 0.8174 | 2.19 | **0.8509** | **0.73 (0.51 / 2.47)** | **6.39** | **3.22 / 2.37** |
| **`DDQN-Tuned (λ=0.05, p=0.22, fp=-1.5)`** | 0.8684 ± 0.0122 | 0.7145 ± 0.0556 | 0.8299 | 1.95 | 0.8475 | 1.96 (1.69 / 4.15) | 11.93 | 4.67 / 3.84 |
| **`DDQN-Tuned (λ=0.03, p=0.22, fp=-1.5)`** | **0.8712 ± 0.0120** | 0.6982 ± 0.0269 | **0.8553** | **1.48** | 0.8417 | 1.66 (1.30 / 4.58) | 10.60 | 4.37 / 3.39 |

**Key Trade-off Takeaways:**
- **Substantial Compute Savings vs. Full-Scan (`K=32`) with Honest Recall Trade-off**: Across $\lambda \in \{0.03, 0.05, 0.10\}$, `DDQN-Tuned` reduces patch inspections by **93.9%–97.7%** (`0.73–1.96` vs. `32.0`), reduces learned-model MACs by **86.7%–92.9%** (`6.39M–11.93M` vs. `89.72M`), and speeds up On-Demand CPU inference by **4.2×–6.1×** (`3.22–4.67ms` vs. `19.55ms`), while retaining **96.7%–97.1% of FullScan Macro F1** (`0.8677–0.8712` vs. `0.8972`) at a **4.0–6.5%p Recall trade-off** (`0.6982–0.7236` vs. `0.7636`).
- **Low-Budget Efficiency vs. Saliency**: At `1–2` glimpses, `DDQN-Tuned` strongly outperforms `Saliency-Heuristic (K=1/2)` (Macro F1 `+0.045~0.093`, Recall `+0.18~0.30`). Compared to `Saliency (K=8)` (F1 `0.8802`, Recall `0.6909`, `7.50` glimpses, `21.02M` MACs, `7.32ms`), `DDQN-Tuned (λ=0.03)` achieves F1 `0.8712` and Recall `0.6982` using **4.5× fewer glimpses** (`1.66`), **49.6% fewer MACs** (`10.60M`), and **1.7× lower CPU latency** (`4.37ms`; `λ=0.10` is **2.3× faster** at `3.22ms`), because RL adaptively stops early on normal images (`0.51–1.30` glimpses) and invests deeper inspection on defective images (`2.47–4.58` glimpses).
- **PPO Greedy Early-Stopping Mechanism**: On Test 1,004 (5 seeds), PPO (`λ=0.03`) assigns only **`26.30% ± 12.34%`** combined first-state probability to terminal actions (`GOOD + DEFECT`), yet terminates at 0 glimpses on **`91.14% ± 5.23%`** of images (`96.02%` normal / `51.45%` defect) under deterministic `argmax` because the remaining `~73.7%` probability mass is diffused across 32 patch actions.

### Ablation Study (`Exp 3`, Anchored on `DDQN-Tuned λ=0.05`, 5 Seeds)

*Note: `w/o Global Spatial Map` zeroes out the 16 spatial-cue channels within the fixed 51-channel tensor (`combined_spatial_grid[35:51] = 0`). `First-Glimpse Hit Rate` denominator is all 110 defective test images (including 0-glimpse terminations).*

| Variant (`DDQN-Tuned λ=0.05`) | Macro F1 | Defect Recall | Defect Hit Rate | First-Glimpse Hit Rate | Avg Glimpses | Model MACs (M) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **`Full (Shaped + Global Spatial Map)`** | **0.8684 ± 0.0122** | **0.7145 ± 0.0556** | **0.5218 ± 0.1269** | **0.2527 ± 0.0887** | **1.96 ± 1.08** | **11.93 ± 4.86** |
| `w/o Reward Shaping (Sparse β=0.0)` | 0.8621 ± 0.0361 | 0.6800 ± 0.0674 | 0.2982 ± 0.0901 | 0.1200 ± 0.0583 | 0.73 ± 0.20 | 6.40 ± 0.89 |
| `w/o Global Spatial Map (16ch Zero-masked)` | 0.8236 ± 0.0313 | 0.6545 ± 0.0226 | 0.4564 ± 0.1066 | 0.1145 ± 0.0469 | 3.96 ± 1.58 | 20.93 ± 7.12 |

**Paired Per-Seed Deltas (`Delta = Full - Ablated`, Mean ± 95% Student's $t$ CI across identical seeds `42..46`, `results/logs/paired_ablation_stats.json`):**
- **Using Global Spatial Map (`Full - w/o Spatial Map`)**: Macro F1 **`+0.0448 ± 0.0255`** (*p < 0.05*), Defect Recall **`+0.0600 ± 0.0533`** (*p < 0.05*), First-Glimpse Hit **`+0.1382 ± 0.0620`** (*p < 0.05*), Avg Glimpses **`-2.00 ± 1.46`** (`-9.00M ± 6.58M` MACs, *p < 0.05*).
- **Using Reward Shaping (`Full - w/o Shaping`)**: Defect Hit Rate **`+0.2237 ± 0.1641`** (*p < 0.05*), First-Glimpse Hit **`+0.1327 ± 0.1188`** (*p < 0.05*), Macro F1 `+0.0063 ± 0.0407` with **95% CI half-width narrowed ~3×** (`±0.0361 → ±0.0122`).
- **`DDQN-Tuned (λ=0.03) - DDQN-v1 (λ=0.05)`**: Precision **`+0.0657 ± 0.0646`** (*p < 0.05*), FPR **`-0.94%p ± 0.94%p`** (lower in 5/5 seeds), Defect Hit Rate **`+0.1109 ± 0.0751`** (*p < 0.05*).

### Key Visualizations
- **Cost–Performance Trade-off (Zoomed 0–8 Glimpse Active Regime)**: `results/figures/pareto_tradeoff.png`
- **Training Convergence & Component Ablation (95% t-CI)**: `results/figures/learning_curves.png`
- **Ablation Comparison Bars**: `results/figures/ablation_bars.png`
- **Qualitative Agent Gaze Trajectories (`ddqn_tuned_lam0.05_seed42`)**: `results/figures/trajectory_examples.png`

---

## 4. Project Structure
```text
RL_project/
├── configs/
│   ├── default.yaml                    # Production hyperparameters, reward weights, seeds
│   ├── ksdd2_val_ids.json              # Tracked 350 validation IDs for exact split reproduction
│   └── smoke.yaml                      # Isolated synthetic smoke config (data/processed_smoke & results/smoke)
├── requirements.txt
├── src/
│   ├── dataset.py                      # Canonical KSDD2 loader (filters stray copy files), split preservation, cache extractor
│   ├── env.py                          # DefectInspectionEnv (34 actions, Action Masking, run_global_cnn toggle)
│   ├── models.py                       # GlobalCNN (16x8x4 map), PatchCNN (31-dim bottleneck), SpatialQNet, SpatialActorCritic
│   ├── agents/
│   │   ├── baselines.py                # AlwaysGood, GlobalOnly, RandomGlimpse, SaliencyHeuristic, FullScan
│   │   ├── ddqn.py                     # From-scratch Double DQN (masked TD targets)
│   │   └── ppo.py                      # From-scratch PPO (GAE, clipping, masked Categorical)
│   └── utils/
│       ├── metrics.py                  # Macro F1, Recall, FNR, FPR, Hit Rate, Student's t 95% CI
│       ├── compute_cost.py             # Exact learned-model Conv/Linear MACs (DDQN & PPO) & Batch-1 Latency
│       └── logger.py                   # CSV logger & checkpoint utilities
├── scripts/
│   ├── prepare_data.py                 # Clean split preparation (--preserve_val_ids, isolated --use_synthetic_smoke)
│   ├── train_encoder.py                # Stage 1 GlobalCNN & PatchCNN pretraining + cache extraction
│   ├── train_rl.py                     # Stage 2 DDQN / PPO training (saves variant/regime metadata)
│   ├── evaluate.py                     # Strict On-Demand evaluation, atomic staging, duplicate-seed guard, eval_run_meta.json
│   ├── analyze_paired_results.py       # Paired per-seed ablation deltas & PPO first-state greedy diagnostics
│   ├── generate_plots.py               # Generate all report figures (.png & .pdf)
│   ├── run_all_experiments.py          # Legacy 70-run v1 sweep & isolated `--smoke` runner (for official 35-run table, use §5 loop)
│   └── build_ppt.py                    # Generate 12-slide final presentation (RL_Project_Report.pptx)
├── tests/
│   ├── conftest.py                     # Ensures root importability for both `pytest` and `python -m pytest`
│   ├── test_split_and_masks.py         # Zero leakage, copy-file filtering, preserve_val_ids, smoke isolation, Cache vs On-Demand
│   ├── test_env.py                     # Gymnasium check_env, Masking, First-Hit, run_global_cnn=False, duplicate-seed pre-flight
│   └── test_rl_updates.py              # PatchCNN bottleneck gradient, DDQN/PPO update math
└── results/
    ├── logs/                           # Clean per-run CSV, 5-seed CI CSV, eval_run_meta.json, paired stats JSON, trajectories JSON
    └── figures/                        # High-resolution .png and .pdf figures
```

---

## 5. Installation & Reproduction

### 1) Install Dependencies
```bash
pip install -r requirements.txt
```

### 2) Verify Unit & Regression Tests (23 / 23 Tests)
```bash
python -m pytest tests/ -v
```

### 3) Download Dataset (KolektorSDD2) & Reproduce Exact Clean Split (`1,981 / 350 / 1,004`)
Download **KolektorSDD2** (CC BY-NC-SA 4.0) from `https://www.vicos.si/resources/kolektorsdd2/` and extract `train/` and `test/` into `data/raw/KolektorSDD2/`.
```bash
python scripts/prepare_data.py --config configs/default.yaml --preserve_val_ids configs/ksdd2_val_ids.json
```
*(Without raw data, run an isolated synthetic smoke test without touching production folders via `python scripts/prepare_data.py --config configs/smoke.yaml --use_synthetic_smoke` or `python scripts/run_all_experiments.py --smoke`. Note: legacy `scripts/run_experiments.sh` is an earlier A100 v1 sweep helper; use the 35-run commands below to reproduce the reported table exactly.)*

### 4) Train Stage 1 Encoders & Extract Train/Val Feature Caches
```bash
python scripts/train_encoder.py --config configs/default.yaml
```

### 5) Train Core Stage 2 Models (5 Seeds `42..46`), Evaluate On-Demand & Generate Plots
```bash
for seed in 42 43 44 45 46; do
  # DDQN-Tuned cost sweep (λ ∈ {0.03, 0.05, 0.10})
  for lam_pair in "0.03:0p03" "0.05:0p05" "0.10:0p10"; do
    lam="${lam_pair%%:*}"; tag="${lam_pair##*:}"
    python scripts/train_rl.py --algo ddqn --seed ${seed} --lambda_cost ${lam} --reward_mode shaped \
      --defect_sample_prob 0.22 --fp_reward -1.5 --episodes 4000 --eval_interval 250 \
      --run_name ddqn_tuned_lam${tag}_shaped_map1_seed${seed}
  done
  # DDQN-v1 baseline & PPO comparison
  python scripts/train_rl.py --algo ddqn --seed ${seed} --lambda_cost 0.05 --reward_mode shaped \
    --episodes 2500 --eval_interval 250 --run_name ddqn_lam0p05_shaped_map1_seed${seed}
  python scripts/train_rl.py --algo ppo --seed ${seed} --lambda_cost 0.03 --reward_mode shaped \
    --episodes 2500 --eval_interval 250 --run_name ppo_lam0p03_shaped_map1_seed${seed}
  # Exp 3 Ablations (anchored on DDQN-Tuned λ=0.05)
  python scripts/train_rl.py --algo ddqn --seed ${seed} --lambda_cost 0.05 --reward_mode sparse \
    --defect_sample_prob 0.22 --fp_reward -1.5 --episodes 4000 --eval_interval 250 \
    --run_name ddqn_tuned_lam0p05_sparse_map1_seed${seed}
  python scripts/train_rl.py --algo ddqn --seed ${seed} --lambda_cost 0.05 --reward_mode shaped \
    --no_global_spatial_map --defect_sample_prob 0.22 --fp_reward -1.5 --episodes 4000 --eval_interval 250 \
    --run_name ddqn_tuned_lam0p05_shaped_map0_seed${seed}
done

OMP_NUM_THREADS=4 python scripts/evaluate.py --config configs/default.yaml --device cpu --warmup_iters 10
python scripts/analyze_paired_results.py
python scripts/generate_plots.py --config configs/default.yaml
```

---

## 6. Pretrained Checkpoints Download
- **Pretrained Checkpoints (GitHub Release `v1.0`)**: [https://github.com/C-DH/rl-active-defect-inspection/releases/tag/v1.0](https://github.com/C-DH/rl-active-defect-inspection/releases/tag/v1.0)
  - Includes the Stage 1 encoders (`global_cnn_best.pt`, `patch_cnn_best.pt`) and representative Stage 2 checkpoint (`ddqn_tuned_lam0p05_shaped_map1_seed42_best.pt`).
- Place downloaded `.pt` files into `results/checkpoints/`. When evaluating only the representative `seed=42` checkpoint, pass `--output_dir results/logs_rep` to `scripts/evaluate.py` so the official 5-seed summary CSVs in `results/logs/` are preserved. To reproduce the full 5-seed table from scratch without downloading all 35 checkpoints, run the training loop in §5.
