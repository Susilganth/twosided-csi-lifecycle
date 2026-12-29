"""Unit tests for Phase 2 GNBMonitor, Phase 3 RootCauseAttributor, and Phase 4 FallbackController."""

import numpy as np
import torch

from src.attribution.attributor import RootCauseAttributor
from src.fallback.controller import FallbackController
from src.monitor.gnb_monitor import GNBMonitor, OBSERVABLE_NAMES


def test_gnb_monitor_detects_collapsed_bits():
    torch.manual_seed(0)
    clean_bits = (torch.rand(160, 64) > 0.5).float()
    clean_h = torch.randn(160, 2, 16, 32)
    mon = GNBMonitor(window_size=16).fit(clean_bits, clean_h)
    mon.calibrate_threshold(clean_bits, clean_h, target_fpr=0.05)

    clean_rep = mon.score_window(clean_bits[:16], clean_h[:16])
    bad_bits = clean_bits[:16].clone()
    bad_bits[:, 32:] = 0.5  # CoarseQuantization-style collapsed trailing bits
    bad_rep = mon.score_window(bad_bits, clean_h[:16])

    assert bad_rep.anomaly_score > clean_rep.anomaly_score
    assert bad_rep.is_anomaly


def test_attributor_predicts_and_explains():
    rng = np.random.default_rng(42)
    d = len(OBSERVABLE_NAMES)
    x_healthy = rng.normal(0.0, 0.3, size=(40, d))
    x_fb = rng.normal(0.0, 0.3, size=(40, d))
    x_fb[:, 3] += 6.0  # bit_flip_rate spike
    x_enc = rng.normal(0.0, 0.3, size=(40, d))
    x_enc[:, 1] -= 8.0  # bit_entropy_min drop

    X = np.vstack([x_healthy, x_fb, x_enc])
    y = ["healthy"] * 40 + ["feedback_path"] * 40 + ["encoder"] * 40
    att = RootCauseAttributor(reg=1.0).fit(X, y)

    z_test = {k: float(x_fb[0, i]) for i, k in enumerate(OBSERVABLE_NAMES)}
    rep = att.predict(z_test, anomaly_score=4.5, is_anomaly=True)
    assert rep.predicted_cause == "feedback_path"
    assert rep.recommended_action == "FALLBACK_TO_LEGACY"
    assert len(rep.top_evidence) == 3
    assert "bit_flip_rate" in rep.explanation_text


def test_fallback_controller_hysteresis():
    ctrl = FallbackController(enter_threshold=3.0, exit_threshold=2.0, enter_patience=2, exit_patience=3)
    # Single spike should not trigger fallback
    assert ctrl.step(4.0) == "AI"
    assert ctrl.step(1.0) == "AI"
    # Two consecutive breaches trigger LEGACY
    assert ctrl.step(3.5) == "AI"
    assert ctrl.step(3.6) == "LEGACY"
    # Must see 3 consecutive good windows below exit_threshold to return to AI
    assert ctrl.step(1.5) == "LEGACY"
    assert ctrl.step(1.5) == "LEGACY"
    assert ctrl.step(1.5) == "AI"
    assert ctrl.num_switches == 2
