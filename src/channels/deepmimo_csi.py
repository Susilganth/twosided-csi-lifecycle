"""DeepMIMO (asu_campus_3p5) held-out cross-simulator CSI loader."""

from __future__ import annotations

from pathlib import Path
import numpy as np
import torch
import deepmimo as dm


def load_or_generate_deepmimo_heldout(
    out_path: str | Path = "data/deepmimo_asu_3p5_test.npz",
    scenarios_dir: str | Path = "data/deepmimo_scenarios",
    scenario: str = "asu_campus_3p5",
    num_samples: int = 3000,
    seed: int = 42,
) -> torch.Tensor:
    """Load or build unit-Frobenius-normalized (N, 2, 16, 32) CSI from DeepMIMO asu_campus_3p5."""
    out_path = Path(out_path)
    if out_path.exists():
        with np.load(out_path) as data:
            if data["h"].shape[0] == num_samples:
                return torch.from_numpy(data["h"]).float()

    scen_dir = Path(scenarios_dir)
    scen_dir.mkdir(parents=True, exist_ok=True)
    if not (scen_dir / scenario).exists():
        dm.download(scenario, output_dir=str(scen_dir))
    dm.config("scenarios_folder", str(scen_dir))
    ds = dm.load(scenario)

    cp = dm.ChannelParameters()
    cp.bs_antenna.shape = [4, 4]
    cp.ue_antenna.shape = [1, 1]
    cp.ofdm.subcarriers = 32
    cp.ofdm.bandwidth = 32 * 30e3
    cp.ofdm.selected_subcarriers = list(range(32))

    ch = ds.compute_channels(cp)  # (N_users, 1, 16, 32) complex64
    h = torch.from_numpy(ch[:, 0, :, :])  # (N_users, 16, 32)

    # Filter out users with near-zero channel energy so normalization is exact
    norms = torch.linalg.norm(h.reshape(h.shape[0], -1), dim=1)
    valid_idx = torch.nonzero(norms > 1e-7, as_tuple=False).squeeze(1).numpy()

    rng = np.random.default_rng(seed)
    chosen = rng.choice(valid_idx, size=min(num_samples, len(valid_idx)), replace=False)
    h_sel = h[chosen]
    norms_sel = torch.linalg.norm(h_sel.reshape(h_sel.shape[0], -1), dim=1).clamp_min(1e-8)
    h_norm = h_sel / norms_sel[:, None, None]
    arr = torch.stack([h_norm.real, h_norm.imag], dim=1).float().numpy()

    out_path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(out_path, h=arr, scenario=scenario, seed=seed)
    return torch.from_numpy(arr).float()
