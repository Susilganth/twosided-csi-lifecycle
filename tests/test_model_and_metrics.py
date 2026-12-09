"""Unit tests for two-sided CSI model and metrics."""

import torch
from src.metrics.csi_metrics import evaluate_all_metrics
from src.models.two_sided import TwoSidedCSIAutoencoder


def test_metrics_perfect_reconstruction():
    x = torch.randn(4, 2, 16, 32)
    x = x / torch.linalg.norm(x.reshape(4, -1), dim=1)[:, None, None, None]
    m = evaluate_all_metrics(x, x, snr_db=10.0)
    assert m["nmse_linear"] < 1e-10
    assert abs(m["sgcs"] - 1.0) < 1e-6
    assert abs(m["rate_bps_hz"] - m["genie_rate_bps_hz"]) < 1e-5


def test_two_sided_model_shapes_and_grad():
    x = torch.randn(4, 2, 16, 32)
    model = TwoSidedCSIAutoencoder(bit_budget=32, hidden_dim=128)
    x_hat, bits, z_q = model(x)
    assert x_hat.shape == (4, 2, 16, 32)
    assert bits.shape == (4, 32)
    assert torch.all((bits == 0.0) | (bits == 1.0))
    loss = ((x_hat - x) ** 2).mean()
    loss.backward()
    # Verify encoder receives gradients through STE quantizer
    enc_grad = next(model.encoder.parameters()).grad
    assert enc_grad is not None and torch.any(enc_grad != 0)
