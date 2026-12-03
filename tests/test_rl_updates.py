"""Unit tests for Stage 1 serial bottleneck gradient flow and DDQN/PPO RL update math."""

from __future__ import annotations

import numpy as np
import pytest
import torch
import torch.nn.functional as F

from src.agents.ddqn import DDQNAgent
from src.agents.ppo import PPOAgent, RolloutBuffer
from src.models import GlobalCNN, PatchCNN


def test_patch_cnn_serial_bottleneck_gradient_flow() -> None:
    model = PatchCNN()
    x = torch.randn((4, 3, 64, 64))
    targets = torch.tensor([[1.0], [0.0], [1.0], [0.0]])

    out = model(x)
    assert out["z"].shape == (4, 31)
    assert out["logit"].shape == (4, 1)

    loss = F.binary_cross_entropy_with_logits(out["logit"], targets)
    loss.backward()

    # Verify gradients reach bottleneck linear layer and convolutional backbone
    bottleneck_grad = model.bottleneck[0].weight.grad
    backbone_grad = model.backbone[0].weight.grad
    classifier_grad = model.classifier.weight.grad
    assert bottleneck_grad is not None and float(bottleneck_grad.abs().sum().item()) > 0.0
    assert backbone_grad is not None and float(backbone_grad.abs().sum().item()) > 0.0
    assert classifier_grad is not None and float(classifier_grad.abs().sum().item()) > 0.0


def test_global_cnn_shapes_and_grid_loss_grad() -> None:
    model = GlobalCNN()
    x = torch.randn((2, 3, 64, 32))
    out = model(x)
    assert out["g"].shape == (2, 64)
    assert out["p_global"].shape == (2, 1)
    assert out["f_global_map"].shape == (2, 16, 8, 4)
    assert out["grid_logits"].shape == (2, 8, 4)

    loss = F.binary_cross_entropy_with_logits(out["grid_logits"], torch.ones((2, 8, 4)))
    loss.backward()
    assert model.spatial_proj[0].weight.grad is not None
    assert float(model.spatial_proj[0].weight.grad.abs().sum().item()) > 0.0


def test_ddqn_td_target_masking_and_update() -> None:
    agent = DDQNAgent(device=torch.device("cpu"), lr=1e-3, gamma=0.99, target_update_freq=2)
    rng = np.random.default_rng(0)

    # Verify online_net masks invalid actions to -1e8
    spatial = torch.randn((2, 51, 8, 4))
    g_feat = torch.randn((2, 65))
    budget = torch.rand((2, 4))
    mask = torch.zeros((2, 34), dtype=torch.bool)
    mask[:, [3, 32, 33]] = True

    q_vals = agent.online_net(spatial, g_feat, budget, action_mask=mask)
    assert torch.all(q_vals[:, 0] < -1e7)
    assert torch.all(q_vals[:, 3] > -1e4)

    # Populate buffer and verify compute_td_loss & update run cleanly
    for i in range(16):
        obs = {
            "combined_spatial_grid": np.random.randn(51, 8, 4).astype(np.float32),
            "global_feat": np.random.randn(65).astype(np.float32),
            "budget_state": np.array([0.5, 0.1, 0.2, 0.2], dtype=np.float32),
            "action_mask": np.ones(34, dtype=np.int8),
        }
        next_mask = np.ones(34, dtype=np.int8)
        next_mask[i % 32] = 0
        next_obs = {
            "combined_spatial_grid": np.random.randn(51, 8, 4).astype(np.float32),
            "global_feat": np.random.randn(65).astype(np.float32),
            "budget_state": np.array([0.4, 0.125, 0.3, 0.25], dtype=np.float32),
            "action_mask": next_mask,
        }
        agent.buffer.add(obs, action=i % 32, reward=-0.03, next_obs=next_obs, done=(i % 4 == 3))

    loss = agent.update(batch_size=8, rng=rng)
    assert loss is not None and np.isfinite(loss)


def test_ppo_gae_and_clipped_update() -> None:
    buf = RolloutBuffer()
    dummy_obs = {
        "combined_spatial_grid": np.zeros((51, 8, 4), dtype=np.float32),
        "global_feat": np.zeros((65,), dtype=np.float32),
        "budget_state": np.zeros((4,), dtype=np.float32),
        "action_mask": np.ones((34,), dtype=np.int8),
    }
    # 2-step trajectory ending at done=True
    buf.add(dummy_obs, action=0, log_prob=-1.0, value=0.5, reward=-0.03, done=False)
    buf.add(dummy_obs, action=33, log_prob=-0.5, value=0.8, reward=1.2, done=True)
    adv, ret = buf.compute_returns_and_advantages(last_value=0.0, gamma=0.99, gae_lambda=0.95)

    # Manual check:
    # t=1 (done=1): delta1 = 1.2 - 0.8 = 0.4; adv1 = 0.4; ret1 = 1.2
    # t=0 (done=0): delta0 = -0.03 + 0.99*0.8 - 0.5 = 0.262; adv0 = 0.262 + 0.99*0.95*0.4 = 0.6382
    assert adv[1] == pytest.approx(0.4, abs=1e-5)
    assert ret[1] == pytest.approx(1.2, abs=1e-5)
    assert adv[0] == pytest.approx(0.6382, abs=1e-5)

    agent = PPOAgent(device=torch.device("cpu"), lr=1e-3, update_epochs=2, minibatch_size=2)
    rng = np.random.default_rng(1)
    # Test masked action selection only picks valid action
    obs_restricted = dict(dummy_obs)
    restricted_mask = np.zeros((34,), dtype=np.int8)
    restricted_mask[32] = 1
    obs_restricted["action_mask"] = restricted_mask
    act, _, _ = agent.select_action(obs_restricted, deterministic=False)
    assert act == 32

    # Test full PPO update step
    for step in range(4):
        obs_step = dict(dummy_obs)
        obs_step["combined_spatial_grid"] = np.random.randn(51, 8, 4).astype(np.float32)
        a, lp, val = agent.select_action(obs_step)
        agent.buffer.add(obs_step, a, lp, val, reward=0.1 if step < 3 else 1.0, done=(step == 3))
    stats = agent.update(last_value=0.0, rng=rng)
    assert np.isfinite(stats["total_loss"])
