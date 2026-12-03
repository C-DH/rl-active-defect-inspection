"""Dataset loading, stratified splitting, 512x256 normalization, synthetic fallback, and feature caching."""

from __future__ import annotations

import json
from pathlib import Path
import re
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
from PIL import Image
from sklearn.model_selection import train_test_split
import torch
from torch.utils.data import Dataset
import torchvision.transforms.functional as TF
from torchvision.transforms import InterpolationMode


IMG_HEIGHT = 512
IMG_WIDTH = 256
GLOBAL_HEIGHT = 64
GLOBAL_WIDTH = 32
PATCH_SIZE = 64
GRID_ROWS = 8
GRID_COLS = 4
PATCH_DEFECT_THRESHOLD = 16
FLIP_MODES: Tuple[str, ...] = ("none", "h", "v", "hv")


def print_ksdd2_download_instructions(raw_dir: str | Path) -> str:
    """Return human-readable KolektorSDD2 setup instructions."""
    target = Path(raw_dir) / "KolektorSDD2"
    return (
        "KolektorSDD2 raw dataset not found.\n"
        f"Expected directory: {target.resolve()}\n"
        "To use the real KolektorSDD2 dataset (CC BY-NC-SA 4.0):\n"
        "  1. Download KolektorSDD2 from https://www.vicos.si/resources/kolektorsdd2/\n"
        f"  2. Extract so that '{target / 'train'}' and '{target / 'test'}' contain PNG images and '*_GT.png' masks.\n"
        "  3. Re-run `python scripts/prepare_data.py` without `--use_synthetic_smoke`.\n"
        "Falling back to realistic synthetic brushed-metal smoke dataset (--use_synthetic_smoke)."
    )


def to_float_image(img: torch.Tensor) -> torch.Tensor:
    """Convert uint8 [0, 255] or float32 [0, 1] image tensor to float32 in [0, 1]."""
    if img.dtype == torch.uint8:
        return img.to(torch.float32) / 255.0
    return img.to(torch.float32)


def make_global_view(img_hr: torch.Tensor) -> torch.Tensor:
    """Downsample (3, 512, 256) HR image to (3, 64, 32) global view via Bilinear interpolation."""
    return TF.resize(
        to_float_image(img_hr),
        [GLOBAL_HEIGHT, GLOBAL_WIDTH],
        interpolation=InterpolationMode.BILINEAR,
        antialias=True,
    )


def extract_patch(img_hr: torch.Tensor, row: int, col: int) -> torch.Tensor:
    """Crop a single 64x64 patch at grid position (row, col) from (3, 512, 256) tensor as float32."""
    y0 = row * PATCH_SIZE
    x0 = col * PATCH_SIZE
    return to_float_image(img_hr[:, y0 : y0 + PATCH_SIZE, x0 : x0 + PATCH_SIZE])


def extract_all_patches(img_hr: torch.Tensor) -> torch.Tensor:
    """Extract all 32 patches in row-major order as float32 (32, 3, 64, 64) tensor."""
    img_f = to_float_image(img_hr)
    patches = img_f.unfold(1, PATCH_SIZE, PATCH_SIZE).unfold(2, PATCH_SIZE, PATCH_SIZE)
    # patches shape: (3, 8, 4, 64, 64) -> (8, 4, 3, 64, 64) -> (32, 3, 64, 64)
    return patches.permute(1, 2, 0, 3, 4).reshape(GRID_ROWS * GRID_COLS, 3, PATCH_SIZE, PATCH_SIZE).contiguous()


def compute_patch_grid_labels(
    mask_hr: torch.Tensor,
    y_img: int,
    orig_mask_centroid_norm: Optional[Tuple[float, float]] = None,
    threshold: int = PATCH_DEFECT_THRESHOLD,
) -> torch.Tensor:
    """Compute 8x4 binary patch defect labels with consistency fallback for defective images.

    Args:
        mask_hr: Binary mask tensor of shape (512, 256) or (1, 512, 256).
        y_img: Image-level binary label (0=normal, 1=defective).
        orig_mask_centroid_norm: Normalized (cy, cx) in [0, 1) from original mask before resize.
        threshold: Minimum defect pixel count per 64x64 patch (default 16).
    """
    if mask_hr.ndim == 3:
        mask_2d = mask_hr.squeeze(0)
    else:
        mask_2d = mask_hr

    if int(y_img) == 0:
        y_grid = torch.zeros((GRID_ROWS, GRID_COLS), dtype=torch.float32)
        assert int(y_grid.sum().item()) == 0
        return y_grid

    # Sum defect pixels in each 64x64 patch
    counts = (
        mask_2d.reshape(GRID_ROWS, PATCH_SIZE, GRID_COLS, PATCH_SIZE)
        .sum(dim=(1, 3))
        .to(torch.int64)
    )
    y_grid = (counts >= threshold).to(torch.float32)

    # Consistency Fallback: ensure every defective image has at least one positive patch
    if int(y_grid.sum().item()) == 0:
        max_count = int(counts.max().item())
        if max_count > 0:
            flat_idx = int(torch.argmax(counts).item())
            r_star, c_star = divmod(flat_idx, GRID_COLS)
        elif orig_mask_centroid_norm is not None:
            cy_norm, cx_norm = orig_mask_centroid_norm
            r_star = min(max(int(cy_norm * GRID_ROWS), 0), GRID_ROWS - 1)
            c_star = min(max(int(cx_norm * GRID_COLS), 0), GRID_COLS - 1)
        else:
            r_star, c_star = GRID_ROWS // 2, GRID_COLS // 2
        y_grid[r_star, c_star] = 1.0

    assert int(y_grid.sum().item()) >= 1, "Defective image must have at least one positive patch."
    return y_grid


def apply_flip(tensor: torch.Tensor, flip_mode: str) -> torch.Tensor:
    """Apply deterministic horizontal/vertical flip on CHW or HW tensor (no 90-degree rotation)."""
    if flip_mode == "none":
        return tensor
    if flip_mode == "h":
        return torch.flip(tensor, dims=[-1])
    if flip_mode == "v":
        return torch.flip(tensor, dims=[-2])
    if flip_mode == "hv":
        return torch.flip(tensor, dims=[-2, -1])
    raise ValueError(f"Unsupported flip_mode '{flip_mode}'. Allowed: {FLIP_MODES}")


def preprocess_pil_pair(
    image: Image.Image,
    mask: Optional[Image.Image],
) -> Dict[str, Any]:
    """Normalize raw PIL image and optional mask into 512x256 HR tensor, 64x32 global view, and 8x4 labels."""
    rgb = image.convert("RGB")
    img_tensor = TF.to_tensor(rgb)  # float32 in [0, 1], shape (3, H_orig, W_orig)
    img_hr_f = TF.resize(
        img_tensor,
        [IMG_HEIGHT, IMG_WIDTH],
        interpolation=InterpolationMode.BILINEAR,
        antialias=True,
    ).clamp(0.0, 1.0)
    img_hr = (img_hr_f * 255.0).round().to(torch.uint8)

    if mask is not None:
        mask_arr = (np.array(mask.convert("L")) > 0).astype(np.uint8)
        y_img = 1 if mask_arr.sum() > 0 else 0
        centroid_norm: Optional[Tuple[float, float]] = None
        if y_img == 1:
            ys, xs = np.where(mask_arr > 0)
            centroid_norm = (
                float(ys.mean()) / float(mask_arr.shape[0]),
                float(xs.mean()) / float(mask_arr.shape[1]),
            )
        mask_t = torch.from_numpy(mask_arr).unsqueeze(0)  # (1, H_orig, W_orig)
        mask_hr = TF.resize(
            mask_t,
            [IMG_HEIGHT, IMG_WIDTH],
            interpolation=InterpolationMode.NEAREST,
        ).squeeze(0).to(torch.uint8)
    else:
        y_img = 0
        centroid_norm = None
        mask_hr = torch.zeros((IMG_HEIGHT, IMG_WIDTH), dtype=torch.uint8)

    img_global = make_global_view(img_hr)
    y_grid = compute_patch_grid_labels(mask_hr, y_img=y_img, orig_mask_centroid_norm=centroid_norm)
    return {
        "img_hr": img_hr,
        "mask_hr": mask_hr,
        "img_global": img_global,
        "y_grid": y_grid,
        "y_img": int(y_img),
    }


def _find_ksdd2_split_dir(base_dir: Path, split_name: str) -> Optional[Path]:
    for candidate in (split_name, split_name.capitalize(), split_name.upper()):
        p = base_dir / candidate
        if p.is_dir():
            return p
    return None


def _scan_ksdd2_folder(split_dir: Path) -> List[Tuple[Path, Path]]:
    """Scan KolektorSDD2 split directory for strictly paired numeric (<ID>.png, <ID>_GT.png) files.

    Rejects stray/duplicate copies (e.g., '10301 (copy).png', '10301_GT (copy).png') and raises
    FileNotFoundError if any valid numeric image is missing its corresponding '<ID>_GT.png' mask.
    """
    pairs: List[Tuple[Path, Path]] = []
    skipped: List[str] = []
    all_pngs = sorted(split_dir.rglob("*.png"))
    mask_map: Dict[str, Path] = {}
    for p in all_pngs:
        m = re.fullmatch(r"(\d+)_GT", p.stem)
        if m is not None:
            mask_map[m.group(1)] = p

    for p in all_pngs:
        if re.fullmatch(r"\d+_GT", p.stem) is not None:
            continue
        if re.fullmatch(r"\d+", p.stem) is None:
            skipped.append(p.name)
            continue
        gt_path = mask_map.get(p.stem)
        if gt_path is None:
            raise FileNotFoundError(
                f"Missing corresponding ground-truth mask '{p.stem}_GT.png' for official KSDD2 image '{p}'."
            )
        pairs.append((p, gt_path))

    if skipped:
        print(f"[KSDD2 Loader] Ignored {len(skipped)} non-canonical/copy files in {split_dir}: {skipped}")
    return pairs


def generate_synthetic_ksdd2_tensors(
    num_train_total: int = 240,
    num_test_total: int = 120,
    defect_ratio: float = 0.20,
    seed: int = 42,
) -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]]]:
    """Generate realistic brushed-metal 512x256 vertical samples with localized defects for smoke testing."""
    rng = np.random.default_rng(seed)

    def _make_split(n_samples: int, split_tag: str) -> List[Dict[str, Any]]:
        n_def = max(2, int(round(n_samples * defect_ratio)))
        labels = np.array([1] * n_def + [0] * (n_samples - n_def), dtype=np.int64)
        rng.shuffle(labels)

        samples: List[Dict[str, Any]] = []
        y_coords = np.linspace(0.0, 1.0, IMG_HEIGHT, dtype=np.float32)[:, None]
        x_coords = np.linspace(0.0, 1.0, IMG_WIDTH, dtype=np.float32)[None, :]

        for idx, y_img in enumerate(labels):
            # Vertical brushed-metal background with subtle streaks and illumination shading
            col_profile = rng.normal(0.0, 0.035, size=(1, IMG_WIDTH)).astype(np.float32)
            row_wave = 0.04 * np.sin(2.0 * np.pi * (y_coords * rng.uniform(1.5, 3.5) + rng.uniform()))
            base_intensity = rng.uniform(0.42, 0.58)
            grain = rng.normal(0.0, 0.025, size=(IMG_HEIGHT, IMG_WIDTH)).astype(np.float32)
            gray = base_intensity + col_profile + row_wave + 0.05 * (x_coords - 0.5) + grain

            # Add benign micro-streaks (can confuse naive saliency heuristics)
            for _ in range(int(rng.integers(1, 4))):
                sx = int(rng.integers(8, IMG_WIDTH - 8))
                sy = int(rng.integers(10, IMG_HEIGHT - 60))
                slen = int(rng.integers(25, 55))
                gray[sy : sy + slen, max(0, sx - 1) : min(IMG_WIDTH, sx + 1)] += rng.uniform(-0.04, 0.04)

            img_np = np.stack([gray, gray * 0.99, gray * 0.98], axis=0)
            mask_np = np.zeros((IMG_HEIGHT, IMG_WIDTH), dtype=np.uint8)

            # Both normal and defective images have 1-2 candidate surface smudges (low-frequency cues
            # visible in 64x32 global view so GlobalCNN cannot perfectly classify at global scale alone)
            num_candidates = 1 if rng.random() < 0.65 else 2
            candidate_cells = rng.choice(GRID_ROWS * GRID_COLS, size=num_candidates, replace=False)
            yy, xx = np.ogrid[:IMG_HEIGHT, :IMG_WIDTH]
            cand_coords: List[Tuple[int, int]] = []
            for cell in candidate_cells:
                r_cell, c_cell = divmod(int(cell), GRID_COLS)
                cy = r_cell * PATCH_SIZE + int(rng.integers(18, PATCH_SIZE - 18))
                cx = c_cell * PATCH_SIZE + int(rng.integers(18, PATCH_SIZE - 18))
                cand_coords.append((cy, cx))
                dist2 = (yy - cy) ** 2 + (xx - cx) ** 2
                smudge = rng.uniform(0.08, 0.14) * np.exp(-dist2 / (2.0 * 13.0 ** 2))
                img_np -= smudge[None, :, :]

            if int(y_img) == 1:
                # Embed sharp high-frequency bipolar micro-crack (+0.38 / -0.38 ridges) in 1-2 candidate cells
                n_def_regions = 1 if len(cand_coords) == 1 or rng.random() < 0.7 else 2
                for cy, cx in cand_coords[:n_def_regions]:
                    length = int(rng.integers(20, 34))
                    angle = rng.uniform(-np.pi, np.pi)
                    nx_perp = -np.sin(angle)
                    ny_perp = np.cos(angle)
                    for step in np.linspace(-length / 2.0, length / 2.0, length * 2):
                        py = int(round(cy + step * np.sin(angle)))
                        px = int(round(cx + step * np.cos(angle)))
                        for offset, amp in ((-1.0, 0.38), (0.0, -0.38), (1.0, 0.38)):
                            ry = int(round(py + offset * ny_perp))
                            rx = int(round(px + offset * nx_perp))
                            if 1 <= ry < IMG_HEIGHT - 1 and 1 <= rx < IMG_WIDTH - 1:
                                y_lo, y_hi = max(0, ry), min(IMG_HEIGHT, ry + 2)
                                x_lo, x_hi = max(0, rx), min(IMG_WIDTH, rx + 2)
                                img_np[:, y_lo:y_hi, x_lo:x_hi] += amp
                                mask_np[y_lo:y_hi, x_lo:x_hi] = 1

            img_hr_f = torch.from_numpy(np.clip(img_np, 0.0, 1.0).astype(np.float32))
            img_hr = (img_hr_f * 255.0).round().to(torch.uint8)
            mask_hr = torch.from_numpy(mask_np)
            img_global = make_global_view(img_hr)
            y_grid = compute_patch_grid_labels(mask_hr, y_img=int(y_img))
            samples.append(
                {
                    "sample_id": f"syn_{split_tag}_{idx:04d}",
                    "img_hr": img_hr,
                    "mask_hr": mask_hr,
                    "img_global": img_global,
                    "y_grid": y_grid,
                    "y_img": int(y_img),
                }
            )
        return samples

    return _make_split(num_train_total, "train"), _make_split(num_test_total, "test")


def _load_real_ksdd2(raw_dir: Path) -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]]]:
    ksdd_root = raw_dir / "KolektorSDD2"
    train_dir = _find_ksdd2_split_dir(ksdd_root, "train")
    test_dir = _find_ksdd2_split_dir(ksdd_root, "test")
    if train_dir is None or test_dir is None:
        raise FileNotFoundError(print_ksdd2_download_instructions(raw_dir))

    def _convert_split(split_dir: Path, prefix: str) -> List[Dict[str, Any]]:
        pairs = _scan_ksdd2_folder(split_dir)
        if not pairs:
            raise RuntimeError(f"No PNG images found in {split_dir}")
        records: List[Dict[str, Any]] = []
        for img_path, gt_path in pairs:
            with Image.open(img_path) as im:
                gt_im = Image.open(gt_path) if gt_path is not None else None
                try:
                    item = preprocess_pil_pair(im, gt_im)
                finally:
                    if gt_im is not None:
                        gt_im.close()
            item["sample_id"] = f"{prefix}_{img_path.stem}"
            records.append(item)
        return records

    return _convert_split(train_dir, "ksdd2_train"), _convert_split(test_dir, "ksdd2_test")


def _pack_split_dict(samples: Sequence[Dict[str, Any]]) -> Dict[str, Any]:
    return {
        "sample_ids": [s["sample_id"] for s in samples],
        "img_hr": torch.stack([s["img_hr"] for s in samples], dim=0),
        "mask_hr": torch.stack([s["mask_hr"] for s in samples], dim=0),
        "img_global": torch.stack([s["img_global"] for s in samples], dim=0),
        "y_grid": torch.stack([s["y_grid"] for s in samples], dim=0),
        "y_img": torch.tensor([s["y_img"] for s in samples], dtype=torch.int64),
    }


def prepare_and_save_splits(
    raw_dir: str | Path,
    processed_dir: str | Path,
    val_ratio: float = 0.15,
    split_seed: int = 42,
    use_synthetic_smoke: bool = False,
    synthetic_train_total: int = 240,
    synthetic_test_total: int = 120,
    synthetic_defect_ratio: float = 0.20,
    preserve_val_ids_from: Optional[str | Path] = None,
) -> Dict[str, Any]:
    """Load real KSDD2 (or explicit synthetic smoke), perform 85:15 stratified train/val split, and save .pt files."""
    raw_path = Path(raw_dir)
    proc_path = Path(processed_dir)
    proc_path.mkdir(parents=True, exist_ok=True)

    ksdd_dir = raw_path / "KolektorSDD2"
    has_real = (
        not use_synthetic_smoke
        and ksdd_dir.is_dir()
        and _find_ksdd2_split_dir(ksdd_dir, "train") is not None
        and _find_ksdd2_split_dir(ksdd_dir, "test") is not None
    )

    if use_synthetic_smoke:
        source_mode = "synthetic_smoke"
        official_train, official_test = generate_synthetic_ksdd2_tensors(
            num_train_total=synthetic_train_total,
            num_test_total=synthetic_test_total,
            defect_ratio=synthetic_defect_ratio,
            seed=split_seed,
        )
    elif has_real:
        source_mode = "kolektor_sdd2"
        official_train, official_test = _load_real_ksdd2(raw_path)
    else:
        raise FileNotFoundError(print_ksdd2_download_instructions(raw_path))

    if preserve_val_ids_from is not None:
        with open(preserve_val_ids_from, "r", encoding="utf-8") as f:
            prev_meta = json.load(f)
        fixed_val_ids = set(prev_meta["val_ids"])
        val_samples = [s for s in official_train if s["sample_id"] in fixed_val_ids]
        train_samples = [s for s in official_train if s["sample_id"] not in fixed_val_ids]
        if len(val_samples) != len(fixed_val_ids):
            raise ValueError(
                f"Expected {len(fixed_val_ids)} preserved val IDs, matched {len(val_samples)} in official train."
            )
    else:
        labels = [s["y_img"] for s in official_train]
        indices = np.arange(len(official_train))
        train_idx, val_idx = train_test_split(
            indices,
            test_size=val_ratio,
            random_state=split_seed,
            stratify=labels,
        )
        train_samples = [official_train[int(i)] for i in train_idx]
        val_samples = [official_train[int(i)] for i in val_idx]

    # Verify zero data leakage and patch label consistency across all splits
    train_ids = set(s["sample_id"] for s in train_samples)
    val_ids = set(s["sample_id"] for s in val_samples)
    test_ids = set(s["sample_id"] for s in official_test)
    assert train_ids.isdisjoint(val_ids), "Train and Val IDs overlap!"
    assert train_ids.isdisjoint(test_ids), "Train and Test IDs overlap!"
    assert val_ids.isdisjoint(test_ids), "Val and Test IDs overlap!"

    for split_name, split_list in (("train", train_samples), ("val", val_samples), ("test", official_test)):
        for s in split_list:
            grid_sum = int(s["y_grid"].sum().item())
            if int(s["y_img"]) == 1:
                assert grid_sum >= 1, f"{split_name} defective sample {s['sample_id']} has empty Y_grid!"
            else:
                assert grid_sum == 0, f"{split_name} normal sample {s['sample_id']} has positive Y_grid!"

    train_dict = _pack_split_dict(train_samples)
    val_dict = _pack_split_dict(val_samples)
    test_dict = _pack_split_dict(official_test)

    torch.save(train_dict, proc_path / "train_split.pt")
    torch.save(val_dict, proc_path / "val_split.pt")
    torch.save(test_dict, proc_path / "test_split.pt")

    meta = {
        "source_mode": source_mode,
        "split_seed": split_seed,
        "val_ratio": val_ratio,
        "counts": {
            "train": {
                "total": len(train_samples),
                "defect": int(train_dict["y_img"].sum().item()),
                "normal": int((1 - train_dict["y_img"]).sum().item()),
            },
            "val": {
                "total": len(val_samples),
                "defect": int(val_dict["y_img"].sum().item()),
                "normal": int((1 - val_dict["y_img"]).sum().item()),
            },
            "test": {
                "total": len(official_test),
                "defect": int(test_dict["y_img"].sum().item()),
                "normal": int((1 - test_dict["y_img"]).sum().item()),
            },
        },
        "train_ids": sorted(train_ids),
        "val_ids": sorted(val_ids),
        "test_ids": sorted(test_ids),
    }
    with open(proc_path / "split_metadata.json", "w", encoding="utf-8") as f:
        json.dump(meta, f, indent=2)
    return meta


class GlobalSplitDataset(Dataset):
    """Dataset yielding global low-res images, image labels, and 8x4 grid labels."""

    def __init__(self, split_data: Dict[str, Any], augment_flips: bool = False) -> None:
        self.img_global = split_data["img_global"]
        self.y_grid = split_data["y_grid"]
        self.y_img = split_data["y_img"]
        self.augment_flips = augment_flips

    def __len__(self) -> int:
        return int(self.img_global.shape[0])

    def __getitem__(self, idx: int) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        img_g = self.img_global[idx]
        y_grid = self.y_grid[idx]
        y_img = self.y_img[idx].to(torch.float32)

        if self.augment_flips:
            if torch.rand(1).item() < 0.5:
                img_g = torch.flip(img_g, dims=[-1])
                y_grid = torch.flip(y_grid, dims=[-1])
            if torch.rand(1).item() < 0.5:
                img_g = torch.flip(img_g, dims=[-2])
                y_grid = torch.flip(y_grid, dims=[-2])

        return img_g, y_grid, y_img


class PatchSplitDataset(Dataset):
    """Dataset yielding 64x64 patches and binary patch labels for Stage 1 PatchCNN."""

    def __init__(self, split_data: Dict[str, Any], augment_flips: bool = False) -> None:
        self.img_hr = split_data["img_hr"]
        self.y_grid = split_data["y_grid"]
        self.augment_flips = augment_flips
        self.num_images = int(self.img_hr.shape[0])
        self.patches_per_image = GRID_ROWS * GRID_COLS

    def __len__(self) -> int:
        return self.num_images * self.patches_per_image

    def __getitem__(self, idx: int) -> Tuple[torch.Tensor, torch.Tensor]:
        img_idx = idx // self.patches_per_image
        cell_idx = idx % self.patches_per_image
        row, col = divmod(cell_idx, GRID_COLS)

        patch = extract_patch(self.img_hr[img_idx], row, col)
        label = self.y_grid[img_idx, row, col].to(torch.float32)

        if self.augment_flips:
            if torch.rand(1).item() < 0.5:
                patch = torch.flip(patch, dims=[-1])
            if torch.rand(1).item() < 0.5:
                patch = torch.flip(patch, dims=[-2])

        return patch, label


@torch.no_grad()
def extract_feature_cache(
    split_data: Dict[str, Any],
    global_cnn: torch.nn.Module,
    patch_cnn: torch.nn.Module,
    device: torch.device,
    flip_modes: Sequence[str] = ("none",),
) -> Dict[str, Any]:
    """Extract deterministic Stage 1 features in eval() mode for fast Stage 2 RL training/val."""
    global_cnn.eval()
    patch_cnn.eval()

    n = int(split_data["img_hr"].shape[0])
    total = n * len(flip_modes)

    out_g = torch.empty((total, 64), dtype=torch.float32)
    out_p_global = torch.empty((total, 1), dtype=torch.float32)
    out_f_global_map = torch.empty((total, 16, GRID_ROWS, GRID_COLS), dtype=torch.float32)
    out_z_grid = torch.empty((total, GRID_ROWS, GRID_COLS, 31), dtype=torch.float32)
    out_p_grid = torch.empty((total, GRID_ROWS, GRID_COLS), dtype=torch.float32)
    out_y_grid = torch.empty((total, GRID_ROWS, GRID_COLS), dtype=torch.float32)
    out_y_img = torch.empty((total,), dtype=torch.int64)
    all_ids: List[str] = []
    all_flips: List[str] = []

    idx = 0
    for flip_mode in flip_modes:
        for i in range(n):
            img_hr = apply_flip(split_data["img_hr"][i], flip_mode)
            mask_hr = apply_flip(split_data["mask_hr"][i], flip_mode)
            y_img = int(split_data["y_img"][i].item())

            img_global = make_global_view(img_hr).unsqueeze(0).to(device)
            g_out = global_cnn(img_global)

            patches = extract_all_patches(img_hr).to(device)  # (32, 3, 64, 64)
            p_out = patch_cnn(patches)

            if flip_mode == "none":
                y_grid = split_data["y_grid"][i]
            else:
                y_grid = compute_patch_grid_labels(mask_hr, y_img=y_img)

            out_g[idx].copy_(g_out["g"].squeeze(0))
            out_p_global[idx].copy_(g_out["p_global"].squeeze(0))
            out_f_global_map[idx].copy_(g_out["f_global_map"].squeeze(0))
            out_z_grid[idx].copy_(p_out["z"].reshape(GRID_ROWS, GRID_COLS, 31))
            out_p_grid[idx].copy_(p_out["prob"].reshape(GRID_ROWS, GRID_COLS))
            out_y_grid[idx].copy_(y_grid)
            out_y_img[idx] = y_img
            all_ids.append(split_data["sample_ids"][i])
            all_flips.append(flip_mode)
            idx += 1

    return {
        "sample_ids": all_ids,
        "flip_modes": all_flips,
        "g": out_g,
        "p_global": out_p_global,
        "f_global_map": out_f_global_map,
        "z_grid": out_z_grid,
        "p_grid": out_p_grid,
        "y_grid": out_y_grid,
        "y_img": out_y_img,
    }
