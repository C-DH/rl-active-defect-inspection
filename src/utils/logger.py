"""CSV logging and PyTorch checkpoint management utilities."""

from __future__ import annotations

import csv
from pathlib import Path
from typing import Any, Dict, Iterable, List

import torch


def ensure_dir(path: str | Path) -> Path:
    """Create directory if it does not exist and return Path object."""
    p = Path(path)
    p.mkdir(parents=True, exist_ok=True)
    return p


class CSVLogger:
    """Append-friendly CSV logger for training curves and evaluation results."""

    def __init__(self, filepath: str | Path, fieldnames: Iterable[str]) -> None:
        self.filepath = Path(filepath)
        ensure_dir(self.filepath.parent)
        self.fieldnames: List[str] = list(fieldnames)
        with open(self.filepath, "w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=self.fieldnames)
            writer.writeheader()

    def log(self, row: Dict[str, Any]) -> None:
        """Append a single dictionary row to the CSV file."""
        filtered = {k: row.get(k, "") for k in self.fieldnames}
        with open(self.filepath, "a", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=self.fieldnames)
            writer.writerow(filtered)


def save_checkpoint(payload: Dict[str, Any], filepath: str | Path) -> Path:
    """Save checkpoint payload safely inside the workspace."""
    path = Path(filepath)
    ensure_dir(path.parent)
    torch.save(payload, path)
    return path


def load_checkpoint(filepath: str | Path, map_location: str | torch.device = "cpu") -> Dict[str, Any]:
    """Load checkpoint payload with weights_only=False compatibility."""
    return torch.load(Path(filepath), map_location=map_location, weights_only=False)
