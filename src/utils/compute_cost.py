"""Exact MACs counting and synchronized Batch-1 On-Demand inference latency measurement."""

from __future__ import annotations

import time
from typing import Callable, Dict, List, Optional, Tuple

import numpy as np
import torch
import torch.nn as nn


def count_module_macs(module: nn.Module, inputs: Tuple[torch.Tensor, ...]) -> int:
    """Count exact Multiply-Accumulate operations (MACs) for Conv2d and Linear layers via hooks."""
    total_macs = 0
    handles: List[torch.utils.hooks.RemovableHandle] = []

    def _conv_hook(mod: nn.Conv2d, inp: Tuple[torch.Tensor, ...], out: torch.Tensor) -> None:
        nonlocal total_macs
        # out shape: (B, C_out, H_out, W_out)
        batch = int(out.shape[0])
        out_elems = int(out[0].numel())  # C_out * H_out * W_out
        kernel_ops = (mod.in_channels // mod.groups) * mod.kernel_size[0] * mod.kernel_size[1]
        total_macs += batch * out_elems * kernel_ops

    def _linear_hook(mod: nn.Linear, inp: Tuple[torch.Tensor, ...], out: torch.Tensor) -> None:
        nonlocal total_macs
        batch = int(out.shape[0]) if out.ndim >= 2 else 1
        total_macs += batch * mod.in_features * mod.out_features

    for m in module.modules():
        if isinstance(m, nn.Conv2d):
            handles.append(m.register_forward_hook(_conv_hook))
        elif isinstance(m, nn.Linear):
            handles.append(m.register_forward_hook(_linear_hook))

    was_training = module.training
    module.eval()
    try:
        with torch.no_grad():
            module(*inputs)
    finally:
        for h in handles:
            h.remove()
        if was_training:
            module.train()

    return int(total_macs)


def compute_model_macs(
    global_cnn: nn.Module,
    patch_cnn: nn.Module,
    policy_net: Optional[nn.Module] = None,
    device: Optional[torch.device] = None,
) -> Dict[str, int]:
    """Compute single-call MACs for GlobalCNN, PatchCNN, and optional PolicyNet."""
    dev = device or next(global_cnn.parameters()).device
    global_in = torch.zeros((1, 3, 64, 32), dtype=torch.float32, device=dev)
    patch_in = torch.zeros((1, 3, 64, 64), dtype=torch.float32, device=dev)

    macs_global = count_module_macs(global_cnn, (global_in,))
    macs_patch = count_module_macs(patch_cnn, (patch_in,))
    macs_policy = 0
    if policy_net is not None:
        spatial_in = torch.zeros((1, 51, 8, 4), dtype=torch.float32, device=dev)
        g_feat_in = torch.zeros((1, 65), dtype=torch.float32, device=dev)
        budget_in = torch.zeros((1, 4), dtype=torch.float32, device=dev)
        macs_policy = count_module_macs(policy_net, (spatial_in, g_feat_in, budget_in))

    return {
        "global_cnn_macs": macs_global,
        "patch_cnn_macs": macs_patch,
        "policy_net_macs": macs_policy,
    }


def compute_episode_macs(
    avg_glimpses: float,
    model_macs: Dict[str, int],
    use_global_cnn: bool = True,
    use_policy_net: bool = True,
) -> float:
    """Compute average per-image MACs reflecting exact module invocation counts."""
    macs = 0.0
    if use_global_cnn:
        macs += float(model_macs["global_cnn_macs"])
    macs += float(avg_glimpses) * float(model_macs["patch_cnn_macs"])
    if use_policy_net:
        macs += (float(avg_glimpses) + 1.0) * float(model_macs["policy_net_macs"])
    return macs


def measure_on_demand_latency(
    run_single_fn: Callable[[int], None],
    num_samples: int,
    device: torch.device,
    warmup_iters: int = 50,
) -> Dict[str, float]:
    """Measure Batch=1 On-Demand inference latency with optional CUDA synchronization."""
    use_cuda = device.type == "cuda" and torch.cuda.is_available()

    if num_samples <= 0:
        return {"mean_ms": 0.0, "std_ms": 0.0, "p50_ms": 0.0, "p95_ms": 0.0}

    # Warmup passes
    for i in range(warmup_iters):
        run_single_fn(i % num_samples)
    if use_cuda:
        torch.cuda.synchronize(device)

    latencies_ms: List[float] = []
    for idx in range(num_samples):
        if use_cuda:
            torch.cuda.synchronize(device)
        t0 = time.perf_counter()
        run_single_fn(idx)
        if use_cuda:
            torch.cuda.synchronize(device)
        t1 = time.perf_counter()
        latencies_ms.append((t1 - t0) * 1000.0)

    arr = np.asarray(latencies_ms, dtype=np.float64)
    return {
        "mean_ms": float(np.mean(arr)),
        "std_ms": float(np.std(arr, ddof=1)) if arr.size > 1 else 0.0,
        "p50_ms": float(np.percentile(arr, 50)),
        "p95_ms": float(np.percentile(arr, 95)),
    }
