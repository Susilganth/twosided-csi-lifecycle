"""Unit tests for CSI data generation, shapes, normalization, determinism, and time sequences."""

import numpy as np
import torch
import yaml
from src.channels.sionna_csi import generate_csi_by_drop_ids, generate_csi_sequences
from src.metrics.csi_metrics import compute_sgcs


def test_csi_split_shape_norm_and_determinism():
    with open("configs/phase0.yaml", "r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)
    data_cfg = cfg["data"]
    drop_ids = np.arange(0, 8, dtype=np.int64)
    a = generate_csi_by_drop_ids("umi", drop_ids, base_seed=123, data_cfg=data_cfg, device="cpu", deterministic=True)
    b = generate_csi_by_drop_ids("umi", drop_ids, base_seed=123, data_cfg=data_cfg, device="cpu", deterministic=True)
    assert a.shape == (8, 2, 16, 32)
    assert np.allclose(a, b, atol=1e-6)
    norms = np.linalg.norm(a.reshape(8, -1), axis=1)
    assert np.allclose(norms, np.ones(8), atol=1e-5)


def test_heldout_uma_generation():
    with open("configs/phase0.yaml", "r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)
    drop_ids = np.arange(0, 4, dtype=np.int64)
    uma = generate_csi_by_drop_ids("uma", drop_ids, base_seed=456, data_cfg=cfg["data"], device="cpu", deterministic=True)
    assert uma.shape == (4, 2, 16, 32)


def test_time_evolving_sequences_determinism_and_speed_effect():
    with open("configs/phase0.yaml", "r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)
    data_cfg = cfg["data"]
    ped_a = generate_csi_sequences("umi", num_drops=4, num_slots=6, slot_duration_s=0.002, speed_mps=1.0, seed=77, data_cfg=data_cfg, device="cpu")
    ped_b = generate_csi_sequences("umi", num_drops=4, num_slots=6, slot_duration_s=0.002, speed_mps=1.0, seed=77, data_cfg=data_cfg, device="cpu")
    veh = generate_csi_sequences("umi", num_drops=4, num_slots=6, slot_duration_s=0.002, speed_mps=15.0, seed=77, data_cfg=data_cfg, device="cpu")

    assert ped_a.shape == (4, 6, 2, 16, 32)
    assert np.allclose(ped_a, ped_b, atol=1e-6)

    # Vehicular speed (15 m/s) should decorrelate faster across slots than pedestrian (1 m/s)
    ped_sgcs = compute_sgcs(torch.from_numpy(ped_a[:, 0]), torch.from_numpy(ped_a[:, -1]))
    veh_sgcs = compute_sgcs(torch.from_numpy(veh[:, 0]), torch.from_numpy(veh[:, -1]))
    assert ped_sgcs > veh_sgcs
