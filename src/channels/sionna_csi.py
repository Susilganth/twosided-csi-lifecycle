"""Sionna 3GPP TR 38.901 (UMi / UMa) CSI dataset generator."""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import Dict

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


def generate_csi_split(
    scenario: str,
    num_samples: int,
    seed: int,
    data_cfg: Dict,
    device: str = "cpu",
    deterministic: bool = True,
) -> np.ndarray:
    """Generate unit-Frobenius-normalized CSI tensors of shape (N, 2, N_t, N_sc)."""
    set_seed(seed, deterministic=deterministic)
    ch_model = _build_channel_model(scenario, data_cfg, device=device)
    num_sc = int(data_cfg["num_subcarriers"])
    sc_spacing = float(data_cfg["subcarrier_spacing_hz"])
    freqs = subcarrier_frequencies(num_sc, sc_spacing, device=device)
    batch_size = min(int(data_cfg.get("gen_batch_size", 100)), num_samples)

    chunks = []
    remaining = num_samples
    while remaining > 0:
        cur_bs = min(batch_size, remaining)
        topo = gen_single_sector_topology(
            batch_size=cur_bs,
            num_ut=1,
            scenario=scenario.lower(),
            device=device,
        )
        ch_model.set_topology(*topo)
        a, tau = ch_model(num_time_samples=1, sampling_frequency=1e6)
        h_freq = cir_to_ofdm_channel(freqs, a, tau, normalize=True)
        # h_freq: [B, 1, 1, 1, N_t, 1, N_sc] -> [B, N_t, N_sc]
        h = h_freq.squeeze(1).squeeze(1).squeeze(1).squeeze(2)
        norms = torch.linalg.norm(h.reshape(cur_bs, -1), dim=1).clamp_min(1e-8)
        h_norm = h / norms[:, None, None]
        ri = torch.stack([h_norm.real, h_norm.imag], dim=1).float().cpu().numpy()
        chunks.append(ri)
        remaining -= cur_bs

    return np.concatenate(chunks, axis=0)


def generate_all_splits(cfg: Dict, force: bool = False) -> Dict[str, Path]:
    """Generate and cache UMi train/val/test and UMa held-out test splits as .npz."""
    data_cfg = cfg["data"]
    out_dir = Path(data_cfg["data_dir"])
    out_dir.mkdir(parents=True, exist_ok=True)
    device = resolve_device(cfg.get("device", "auto"))
    base_seed = int(cfg["seed"])
    deterministic = bool(cfg.get("deterministic", True))

    primary = str(data_cfg["primary_scenario"])
    heldout = str(data_cfg["heldout_scenario"])
    splits = data_cfg["splits"]
    offsets = data_cfg["split_seed_offsets"]

    split_specs = {
        "train": (primary, int(splits["train"]), base_seed + int(offsets["train"]), f"{primary}_train.npz"),
        "val": (primary, int(splits["val"]), base_seed + int(offsets["val"]), f"{primary}_val.npz"),
        "test": (primary, int(splits["test"]), base_seed + int(offsets["test"]), f"{primary}_test.npz"),
        "heldout_test": (heldout, int(splits["heldout_test"]), base_seed + int(offsets["heldout_test"]), f"{heldout}_heldout_test.npz"),
    }

    paths: Dict[str, Path] = {}
    for split_name, (scenario, n_samples, seed, fname) in split_specs.items():
        fpath = out_dir / fname
        paths[split_name] = fpath
        if fpath.exists() and not force:
            continue
        arr = generate_csi_split(
            scenario=scenario,
            num_samples=n_samples,
            seed=seed,
            data_cfg=data_cfg,
            device=device,
            deterministic=deterministic,
        )
        np.savez_compressed(
            fpath,
            h=arr,
            scenario=scenario,
            seed=seed,
            carrier_frequency_hz=float(data_cfg["carrier_frequency_hz"]),
            subcarrier_spacing_hz=float(data_cfg["subcarrier_spacing_hz"]),
        )
    return paths


def load_csi_split(path: str | Path) -> torch.Tensor:
    """Load cached CSI split (.npz) as float32 tensor of shape (N, 2, N_t, N_sc)."""
    with np.load(path) as data:
        return torch.from_numpy(data["h"]).float()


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
        print(f"{k}: {p} shape={tuple(t.shape)}")


if __name__ == "__main__":
    main()
