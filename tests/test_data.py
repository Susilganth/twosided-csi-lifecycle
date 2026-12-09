"""Unit tests for CSI data generation, shapes, normalization, and determinism."""

import numpy as np
import yaml
from src.channels.sionna_csi import generate_csi_split


def test_csi_split_shape_norm_and_determinism():
    with open("configs/phase0.yaml", "r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)
    data_cfg = cfg["data"]
    a = generate_csi_split("umi", 8, seed=123, data_cfg=data_cfg, device="cpu", deterministic=True)
    b = generate_csi_split("umi", 8, seed=123, data_cfg=data_cfg, device="cpu", deterministic=True)
    assert a.shape == (8, 2, 16, 32)
    assert np.allclose(a, b, atol=1e-6)
    norms = np.linalg.norm(a.reshape(8, -1), axis=1)
    assert np.allclose(norms, np.ones(8), atol=1e-5)


def test_heldout_uma_generation():
    with open("configs/phase0.yaml", "r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)
    uma = generate_csi_split("uma", 4, seed=456, data_cfg=cfg["data"], device="cpu", deterministic=True)
    assert uma.shape == (4, 2, 16, 32)
