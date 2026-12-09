"""Sionna 3GPP TR 38.901 (UMi / UMa) drop-based CSI and time-evolving sequence generators."""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import Dict, Tuple

import numpy as np
import torch
import yaml
from sionna.phy.channel import (
    cir_to_ofdm_channel,
    gen_single_sector_topology,
    subcarrier_frequencies,
    tr38901,
)

from src.utils import resolve_device, set_seed


def _build_channel_model(scenario: str, data_cfg: Dict, device: str):
    fc = float(data_cfg["carrier_frequency_hz"])
    ut_array = tr38901.PanelArray(
        num_rows_per_panel=1,
        num_cols_per_panel=1,
        polarization="single",
        polarization_type="V",
        antenna_pattern="omni",
        carrier_frequency=fc,
        device=device,
    )
    bs_array = tr38901.PanelArray(
        num_rows_per_panel=int(data_cfg["bs_rows"]),
        num_cols_per_panel=int(data_cfg["bs_cols"]),
        polarization=str(data_cfg["polarization"]),
        polarization_type="V",
        antenna_pattern="38.901",
        carrier_frequency=fc,
        device=device,
    )
    sc_lower = scenario.lower()
    if sc_lower == "umi":
        cls = tr38901.UMi
    elif sc_lower == "uma":
        cls = tr38901.UMa
    else:
        raise ValueError(f"Unsupported 3GPP 38.901 scenario: {scenario}")

    return cls(
        carrier_frequency=fc,
        o2i_model=str(data_cfg["o2i_model"]),
        ut_array=ut_array,
        bs_array=bs_array,
        direction=str(data_cfg["direction"]),
        device=device,
    )


def assign_drop_id_splits(
    n_train: int, n_val: int, n_test: int
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Assign strictly disjoint channel drop IDs across train, val, and test splits."""
    train_ids = np.arange(0, n_train, dtype=np.int64)
    val_ids = np.arange(n_train, n_train + n_val, dtype=np.int64)
    test_ids = np.arange(n_train + n_val, n_train + n_val + n_test, dtype=np.int64)
    return train_ids, val_ids, test_ids


def generate_csi_by_drop_ids(
    scenario: str,
    drop_ids: np.ndarray,
    base_seed: int,
    data_cfg: Dict,
    device: str = "cpu",
    deterministic: bool = True,
) -> np.ndarray:
    """Generate unit-Frobenius-normalized CSI tensors (N, 2, N_t, N_sc) keyed by drop_ids."""
    ch_model = _build_channel_model(scenario, data_cfg, device=device)
    num_sc = int(data_cfg["num_subcarriers"])
    sc_spacing = float(data_cfg["subcarrier_spacing_hz"])
    freqs = subcarrier_frequencies(num_sc, sc_spacing, device=device)
    batch_size = int(data_cfg.get("gen_batch_size", 200))

    chunks = []
    for start in range(0, len(drop_ids), batch_size):
        batch_ids = drop_ids[start : start + batch_size]
        cur_bs = len(batch_ids)
        # Seed deterministically per drop-batch so each drop_id maps to a unique channel drop
        set_seed(int(base_seed) + int(batch_ids[0]), deterministic=deterministic)
        topo = gen_single_sector_topology(
            batch_size=cur_bs,
            num_ut=1,
            scenario=scenario.lower(),
            device=device,
        )
        ch_model.set_topology(*topo)
        a, tau = ch_model(num_time_samples=1, sampling_frequency=1e6)
        h_freq = cir_to_ofdm_channel(freqs, a, tau, normalize=True)
        h = h_freq.squeeze(1).squeeze(1).squeeze(1).squeeze(2)  # (B, N_t, N_sc)
        norms = torch.linalg.norm(h.reshape(cur_bs, -1), dim=1).clamp_min(1e-8)
        h_norm = h / norms[:, None, None]
        ri = torch.stack([h_norm.real, h_norm.imag], dim=1).float().cpu().numpy()
        chunks.append(ri)

    return np.concatenate(chunks, axis=0)


def generate_csi_sequences(
    scenario: str,
    num_drops: int,
    num_slots: int,
    slot_duration_s: float,
    speed_mps: float,
    seed: int,
    data_cfg: Dict,
    device: str = "cpu",
    deterministic: bool = True,
) -> np.ndarray:
    """Generate time-evolving CSI sequences of shape (num_drops, num_slots, 2, N_t, N_sc)."""
    set_seed(seed, deterministic=deterministic)
    ch_model = _build_channel_model(scenario, data_cfg, device=device)
    num_sc = int(data_cfg["num_subcarriers"])
    sc_spacing = float(data_cfg["subcarrier_spacing_hz"])
    freqs = subcarrier_frequencies(num_sc, sc_spacing, device=device)
    sampling_freq = 1.0 / float(slot_duration_s)

    topo = gen_single_sector_topology(
        batch_size=num_drops,
        num_ut=1,
        scenario=scenario.lower(),
        min_ut_velocity=float(speed_mps),
        max_ut_velocity=float(speed_mps),
        device=device,
    )
    ch_model.set_topology(*topo)
    a, tau = ch_model(num_time_samples=num_slots, sampling_frequency=sampling_freq)
    h_freq = cir_to_ofdm_channel(freqs, a, tau, normalize=True)
    # h_freq: [B, 1, 1, 1, N_t, num_slots, N_sc] -> [B, num_slots, N_t, N_sc]
    h = h_freq.squeeze(1).squeeze(1).squeeze(1).permute(0, 2, 1, 3)
    norms = torch.linalg.norm(h.reshape(num_drops, num_slots, -1), dim=2).clamp_min(1e-8)
    h_norm = h / norms[:, :, None, None]
    return torch.stack([h_norm.real, h_norm.imag], dim=2).float().cpu().numpy()


def generate_all_splits(cfg: Dict, force: bool = False) -> Dict[str, Path]:
    """Generate and cache drop-disjoint UMi train/val/test and UMa held-out test splits."""
    data_cfg = cfg["data"]
    out_dir = Path(data_cfg["data_dir"])
    out_dir.mkdir(parents=True, exist_ok=True)
    device = resolve_device(cfg.get("device", "auto"))
    base_seed = int(cfg["seed"])
    deterministic = bool(cfg.get("deterministic", True))

    primary = str(data_cfg["primary_scenario"])
    heldout = str(data_cfg["heldout_scenario"])
    splits = data_cfg["splits"]

    train_ids, val_ids, test_ids = assign_drop_id_splits(
        int(splits["train"]), int(splits["val"]), int(splits["test"])
    )
    heldout_ids = np.arange(0, int(splits["heldout_test"]), dtype=np.int64)

    split_specs = {
        "train": (primary, train_ids, base_seed + 10000, f"{primary}_train.npz"),
        "val": (primary, val_ids, base_seed + 10000, f"{primary}_val.npz"),
        "test": (primary, test_ids, base_seed + 10000, f"{primary}_test.npz"),
        "heldout_test": (heldout, heldout_ids, base_seed + 500000, f"{heldout}_heldout_test.npz"),
    }

    paths: Dict[str, Path] = {}
    for split_name, (scenario, drop_ids, split_seed, fname) in split_specs.items():
        fpath = out_dir / fname
        paths[split_name] = fpath
        if fpath.exists() and not force:
            # Verify existing cached split has matching size and drop_ids metadata
            with np.load(fpath) as existing:
                if "drop_ids" in existing and len(existing["drop_ids"]) == len(drop_ids):
                    continue
        arr = generate_csi_by_drop_ids(
            scenario=scenario,
            drop_ids=drop_ids,
            base_seed=split_seed,
            data_cfg=data_cfg,
            device=device,
            deterministic=deterministic,
        )
        np.savez_compressed(
            fpath,
            h=arr,
            drop_ids=drop_ids,
            scenario=scenario,
            base_seed=split_seed,
            carrier_frequency_hz=float(data_cfg["carrier_frequency_hz"]),
            subcarrier_spacing_hz=float(data_cfg["subcarrier_spacing_hz"]),
        )
    return paths


def load_csi_split(path: str | Path) -> torch.Tensor:
    """Load cached CSI split (.npz) as float32 tensor of shape (N, 2, N_t, N_sc)."""
    with np.load(path) as data:
        return torch.from_numpy(data["h"]).float()


def load_drop_ids(path: str | Path) -> np.ndarray:
    """Load drop_ids array from a cached CSI split (.npz)."""
    with np.load(path) as data:
        return data["drop_ids"]


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate Sionna 3GPP 38.901 CSI splits.")
    parser.add_argument("--config", type=str, default="configs/phase0.yaml")
    parser.add_argument("--force", action="store_true")
    args = parser.parse_args()

    with open(args.config, "r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)
    paths = generate_all_splits(cfg, force=args.force)
    for k, p in paths.items():
        t = load_csi_split(p)
        d = load_drop_ids(p)
        print(f"{k}: {p} shape={tuple(t.shape)} drop_ids=[{d[0]}..{d[-1]}]")


if __name__ == "__main__":
    main()
