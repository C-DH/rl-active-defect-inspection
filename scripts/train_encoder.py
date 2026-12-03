"""Stage 1: Pretrain GlobalCNN and PatchCNN on train split and extract deterministic feature caches."""

from __future__ import annotations

import argparse
import gc
import json
import os
from pathlib import Path
import random
import sys

import numpy as np
from sklearn.metrics import f1_score
import torch
import torch.nn as nn
from torch.utils.data import DataLoader
import yaml

ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from src.agents.baselines import tune_thresholds_on_val
from src.dataset import (
    GlobalSplitDataset,
    PatchSplitDataset,
    extract_feature_cache,
)
from src.models import GlobalCNN, PatchCNN
from src.utils.logger import CSVLogger, ensure_dir, load_checkpoint, save_checkpoint


def set_seed(seed: int) -> None:
    n_threads = int(os.environ.get("OMP_NUM_THREADS", min(4, os.cpu_count() or 1)))
    torch.set_num_threads(max(1, n_threads))
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def _best_macro_f1_over_thresholds(y_true: np.ndarray, probs: np.ndarray) -> float:
    best = 0.0
    for tau in np.linspace(0.1, 0.9, 17):
        preds = (probs >= tau).astype(np.int64)
        score = float(f1_score(y_true, preds, average="macro", zero_division=0))
        if score > best:
            best = score
    return best


def train_global_cnn(
    train_data: dict,
    val_data: dict,
    cfg: dict,
    device: torch.device,
    epochs: int,
    ckpt_path: Path,
    log_path: Path,
) -> GlobalCNN:
    s1_cfg = cfg["stage1"]
    train_ds = GlobalSplitDataset(train_data, augment_flips=True)
    val_ds = GlobalSplitDataset(val_data, augment_flips=False)
    train_loader = DataLoader(train_ds, batch_size=int(s1_cfg["batch_size"]), shuffle=True)
    val_loader = DataLoader(val_ds, batch_size=int(s1_cfg["batch_size"]), shuffle=False)

    n_def = max(1, int(train_data["y_img"].sum().item()))
    n_norm = max(1, int((1 - train_data["y_img"]).sum().item()))
    pos_weight_img = torch.tensor([min(20.0, float(n_norm) / float(n_def))], device=device)

    grid_pos = max(1, int(train_data["y_grid"].sum().item()))
    grid_neg = max(1, int(train_data["y_grid"].numel() - grid_pos))
    pos_weight_grid = torch.tensor([min(30.0, float(grid_neg) / float(grid_pos))], device=device)

    bce_img = nn.BCEWithLogitsLoss(pos_weight=pos_weight_img)
    bce_grid = nn.BCEWithLogitsLoss(pos_weight=pos_weight_grid)
    grid_w = float(s1_cfg.get("global_grid_loss_weight", 0.5))

    model = GlobalCNN().to(device)
    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=float(s1_cfg["lr"]),
        weight_decay=float(s1_cfg["weight_decay"]),
    )
    logger = CSVLogger(log_path, ["epoch", "train_loss", "val_loss", "val_macro_f1"])

    best_f1 = -1.0
    for epoch in range(1, epochs + 1):
        model.train()
        train_loss_sum = 0.0
        n_batches = 0
        for img_g, y_grid, y_img in train_loader:
            img_g = img_g.to(device)
            y_grid = y_grid.to(device)
            y_img = y_img.to(device).unsqueeze(1)

            out = model(img_g)
            loss_img = bce_img(out["logit_global"], y_img)
            loss_grid = bce_grid(out["grid_logits"], y_grid)
            loss = loss_img + grid_w * loss_grid

            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            train_loss_sum += float(loss.item())
            n_batches += 1

        model.eval()
        val_loss_sum = 0.0
        val_batches = 0
        val_probs, val_targets = [], []
        with torch.no_grad():
            for img_g, y_grid, y_img in val_loader:
                img_g = img_g.to(device)
                y_grid = y_grid.to(device)
                y_img_t = y_img.to(device).unsqueeze(1)
                out = model(img_g)
                loss = bce_img(out["logit_global"], y_img_t) + grid_w * bce_grid(out["grid_logits"], y_grid)
                val_loss_sum += float(loss.item())
                val_batches += 1
                val_probs.append(out["p_global"].squeeze(1).cpu().numpy())
                val_targets.append(y_img.numpy().astype(np.int64))

        vp = np.concatenate(val_probs)
        vt = np.concatenate(val_targets)
        val_f1 = _best_macro_f1_over_thresholds(vt, vp)
        tr_loss = train_loss_sum / max(1, n_batches)
        va_loss = val_loss_sum / max(1, val_batches)
        logger.log(
            {"epoch": epoch, "train_loss": f"{tr_loss:.4f}", "val_loss": f"{va_loss:.4f}", "val_macro_f1": f"{val_f1:.4f}"}
        )

        if val_f1 >= best_f1:
            best_f1 = val_f1
            save_checkpoint({"model": model.state_dict(), "val_macro_f1": best_f1, "epoch": epoch}, ckpt_path)

    best_ckpt = torch.load(ckpt_path, map_location=device, weights_only=False)
    model.load_state_dict(best_ckpt["model"])
    model.eval()
    print(f"[GlobalCNN] Best val Macro F1: {best_f1:.4f}")
    return model


def train_patch_cnn(
    train_data: dict,
    val_data: dict,
    cfg: dict,
    device: torch.device,
    epochs: int,
    ckpt_path: Path,
    log_path: Path,
) -> PatchCNN:
    s1_cfg = cfg["stage1"]
    train_ds = PatchSplitDataset(train_data, augment_flips=True)
    val_ds = PatchSplitDataset(val_data, augment_flips=False)
    train_loader = DataLoader(train_ds, batch_size=int(s1_cfg["patch_batch_size"]), shuffle=True)
    val_loader = DataLoader(val_ds, batch_size=int(s1_cfg["patch_batch_size"]), shuffle=False)

    grid_pos = max(1, int(train_data["y_grid"].sum().item()))
    grid_neg = max(1, int(train_data["y_grid"].numel() - grid_pos))
    pos_weight = torch.tensor([min(30.0, float(grid_neg) / float(grid_pos))], device=device)
    criterion = nn.BCEWithLogitsLoss(pos_weight=pos_weight)

    model = PatchCNN().to(device)
    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=float(s1_cfg["lr"]),
        weight_decay=float(s1_cfg["weight_decay"]),
    )
    logger = CSVLogger(log_path, ["epoch", "train_loss", "val_loss", "val_patch_macro_f1"])

    best_f1 = -1.0
    for epoch in range(1, epochs + 1):
        model.train()
        train_loss_sum = 0.0
        n_batches = 0
        for patches, labels in train_loader:
            patches = patches.to(device)
            labels = labels.to(device).unsqueeze(1)
            out = model(patches)
            loss = criterion(out["logit"], labels)
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            train_loss_sum += float(loss.item())
            n_batches += 1

        model.eval()
        val_loss_sum = 0.0
        val_batches = 0
        val_probs, val_targets = [], []
        with torch.no_grad():
            for patches, labels in val_loader:
                patches = patches.to(device)
                labels_t = labels.to(device).unsqueeze(1)
                out = model(patches)
                loss = criterion(out["logit"], labels_t)
                val_loss_sum += float(loss.item())
                val_batches += 1
                val_probs.append(out["prob"].squeeze(1).cpu().numpy())
                val_targets.append(labels.numpy().astype(np.int64))

        vp = np.concatenate(val_probs)
        vt = np.concatenate(val_targets)
        val_f1 = _best_macro_f1_over_thresholds(vt, vp)
        tr_loss = train_loss_sum / max(1, n_batches)
        va_loss = val_loss_sum / max(1, val_batches)
        logger.log(
            {
                "epoch": epoch,
                "train_loss": f"{tr_loss:.4f}",
                "val_loss": f"{va_loss:.4f}",
                "val_patch_macro_f1": f"{val_f1:.4f}",
            }
        )

        if val_f1 >= best_f1:
            best_f1 = val_f1
            save_checkpoint({"model": model.state_dict(), "val_patch_macro_f1": best_f1, "epoch": epoch}, ckpt_path)

    best_ckpt = torch.load(ckpt_path, map_location=device, weights_only=False)
    model.load_state_dict(best_ckpt["model"])
    model.eval()
    print(f"[PatchCNN] Best val patch Macro F1: {best_f1:.4f}")
    return model


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Stage 1: Pretrain GlobalCNN and PatchCNN and cache features.")
    parser.add_argument("--config", type=str, default="configs/default.yaml")
    parser.add_argument("--epochs", type=int, default=None)
    parser.add_argument("--seed", type=int, default=None)
    parser.add_argument("--device", type=str, default=None)
    parser.add_argument("--no_train_flips", action="store_true", help="Cache only unflipped train images for faster runs.")
    parser.add_argument("--cache_only", action="store_true", help="Load existing Stage 1 checkpoints and extract caches.")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    with open(args.config, "r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)

    seed = int(args.seed if args.seed is not None else cfg["project"]["seed"])
    set_seed(seed)

    if args.device:
        device = torch.device(args.device)
    else:
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Stage 1 running on device: {device}")

    proc_dir = Path(cfg["data"]["processed_dir"])
    ckpt_dir = ensure_dir(cfg["paths"]["checkpoints_dir"])
    logs_dir = ensure_dir(cfg["paths"]["logs_dir"])

    epochs = int(args.epochs if args.epochs is not None else cfg["stage1"]["epochs"])

    global_ckpt_path = ckpt_dir / "global_cnn_best.pt"
    patch_ckpt_path = ckpt_dir / "patch_cnn_best.pt"

    if args.cache_only:
        global_cnn = GlobalCNN().to(device)
        global_cnn.load_state_dict(load_checkpoint(global_ckpt_path, map_location=device)["model"])
        global_cnn.eval()
        patch_cnn = PatchCNN().to(device)
        patch_cnn.load_state_dict(load_checkpoint(patch_ckpt_path, map_location=device)["model"])
        patch_cnn.eval()
        print("Loaded existing Stage 1 checkpoints (--cache_only).")
    else:
        train_data = torch.load(proc_dir / "train_split.pt", map_location="cpu", weights_only=False)
        val_data = torch.load(proc_dir / "val_split.pt", map_location="cpu", weights_only=False)
        global_cnn = train_global_cnn(
            train_data=train_data,
            val_data=val_data,
            cfg=cfg,
            device=device,
            epochs=epochs,
            ckpt_path=global_ckpt_path,
            log_path=logs_dir / "stage1_global_cnn.csv",
        )
        patch_cnn = train_patch_cnn(
            train_data=train_data,
            val_data=val_data,
            cfg=cfg,
            device=device,
            epochs=epochs,
            ckpt_path=patch_ckpt_path,
            log_path=logs_dir / "stage1_patch_cnn.csv",
        )
        del train_data, val_data
        gc.collect()

    flip_modes = ("none",) if args.no_train_flips else ("none", "h", "v", "hv")
    print(f"Extracting deterministic feature caches (train flips={flip_modes})...")
    train_data = torch.load(proc_dir / "train_split.pt", map_location="cpu", weights_only=False)
    train_cache = extract_feature_cache(train_data, global_cnn, patch_cnn, device=device, flip_modes=flip_modes)
    torch.save(train_cache, proc_dir / "train_cache.pt")
    del train_data, train_cache
    gc.collect()

    val_data = torch.load(proc_dir / "val_split.pt", map_location="cpu", weights_only=False)
    val_cache = extract_feature_cache(val_data, global_cnn, patch_cnn, device=device, flip_modes=("none",))
    torch.save(val_cache, proc_dir / "val_cache.pt")
    del val_data
    gc.collect()

    thresholds = tune_thresholds_on_val(val_cache)
    with open(logs_dir / "stage1_thresholds.json", "w", encoding="utf-8") as f:
        json.dump(thresholds, f, indent=2)
    print("Stage 1 complete. Tuned val thresholds:", json.dumps(thresholds, indent=2))


if __name__ == "__main__":
    n_threads = int(os.environ.get("OMP_NUM_THREADS", min(4, os.cpu_count() or 1)))
    torch.set_num_threads(max(1, n_threads))
    torch.set_num_interop_threads(1)
    main()
