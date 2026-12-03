#!/usr/bin/env bash
set -euo pipefail

# Prevent OpenMP/Interop thread contention on multi-core container hosts
export OMP_NUM_THREADS=1
export MKL_NUM_THREADS=1
export OPENBLAS_NUM_THREADS=1

# Master Specification v2.1 Full Experiment Pipeline (Anchor Reuse + 5 Seeds)
SEEDS=(42 43 44 45 46)

echo "=== Step 1: Data Preparation ==="
python scripts/prepare_data.py --config configs/default.yaml

echo "=== Step 2: Stage 1 Visual Encoder Pretraining & Feature Caching ==="
python scripts/train_encoder.py --config configs/default.yaml

echo "=== Step 3: Exp 1 Anchor (lambda=0.03, shaped, 51ch Spatial Map) ==="
for algo in ddqn ppo; do
  for seed in "${SEEDS[@]}"; do
    python scripts/train_rl.py --config configs/default.yaml --algo "${algo}" --lambda_cost 0.03 --reward_mode shaped --seed "${seed}"
  done
done

echo "=== Step 4: Exp 2 Cost Pareto Sweep (reusing lambda=0.03 anchor) ==="
for algo in ddqn ppo; do
  for lam in 0.0 0.02 0.05 0.10; do
    for seed in "${SEEDS[@]}"; do
      python scripts/train_rl.py --config configs/default.yaml --algo "${algo}" --lambda_cost "${lam}" --reward_mode shaped --seed "${seed}"
    done
  done
done

echo "=== Step 5: Exp 3 Ablations (Sparse Reward & w/o Global Spatial Map, reusing Full anchor) ==="
for algo in ddqn ppo; do
  for seed in "${SEEDS[@]}"; do
    python scripts/train_rl.py --config configs/default.yaml --algo "${algo}" --lambda_cost 0.03 --reward_mode sparse --seed "${seed}"
    python scripts/train_rl.py --config configs/default.yaml --algo "${algo}" --lambda_cost 0.03 --reward_mode shaped --no_global_spatial_map --seed "${seed}"
  done
done

echo "=== Step 6: On-Demand Test Set Evaluation & Cost Profiling ==="
python scripts/evaluate.py --config configs/default.yaml

echo "=== Step 7: Generate Exp 1~3 PPT Figures ==="
python scripts/generate_plots.py --config configs/default.yaml

echo "=== Step 8: FP-Suppressed DDQN-Tuned (p=0.22, fp=-1.5, 4000 ep) & Updated Figures ==="
for lam in 0.03 0.05; do
  lam_tag="${lam/./p}"
  for seed in "${SEEDS[@]}"; do
    python scripts/train_rl.py --config configs/default.yaml --algo ddqn \
      --lambda_cost "${lam}" --reward_mode shaped \
      --defect_sample_prob 0.22 --fp_reward -1.5 \
      --episodes 4000 --eval_interval 500 --seed "${seed}" \
      --run_name "ddqn_tuned_lam${lam_tag}_seed${seed}"
  done
done
python scripts/eval_tuned_ddqn.py --lambdas 0p03 0p05
python scripts/save_tuned_report_assets.py

echo "All experiments, On-Demand evaluations, tuned DDQN runs, and plots completed!"
