"""Task 0: Legacy Type-II configuration sweep (0a) and 2x-epoch convergence check (0b)."""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import Dict, List

import pandas as pd
import yaml

from src.baselines.codebook_pmi import TypeIIConfig, evaluate_codebook_baseline
from src.channels.sionna_csi import load_csi_split
from src.models.train_two_sided import train_and_evaluate_two_sided
from src.utils import resolve_device


SWEEP_CANDIDATES: Dict[int, List[TypeIIConfig]] = {
    16: [
        TypeIIConfig(num_beams=1, num_subbands=4, mag_bits=1, phase_bits=2, os_r=1, os_c=1),
        TypeIIConfig(num_beams=1, num_subbands=4, mag_bits=0, phase_bits=3, os_r=1, os_c=1),
        TypeIIConfig(num_beams=1, num_subbands=2, mag_bits=2, phase_bits=4, os_r=1, os_c=1),
        TypeIIConfig(num_beams=2, num_subbands=2, mag_bits=1, phase_bits=1, os_r=1, os_c=1),
        TypeIIConfig(num_beams=1, num_subbands=2, mag_bits=1, phase_bits=4, os_r=2, os_c=2),
    ],
    32: [
        TypeIIConfig(num_beams=2, num_subbands=4, mag_bits=1, phase_bits=2, os_r=1, os_c=1),
        TypeIIConfig(num_beams=2, num_subbands=4, mag_bits=0, phase_bits=3, os_r=1, os_c=1),
        TypeIIConfig(num_beams=1, num_subbands=4, mag_bits=2, phase_bits=5, os_r=1, os_c=1),
        TypeIIConfig(num_beams=4, num_subbands=2, mag_bits=1, phase_bits=1, os_r=1, os_c=1),
        TypeIIConfig(num_beams=2, num_subbands=2, mag_bits=2, phase_bits=3, os_r=2, os_c=2),
    ],
    64: [
        TypeIIConfig(num_beams=4, num_subbands=4, mag_bits=1, phase_bits=2, os_r=1, os_c=1),
        TypeIIConfig(num_beams=4, num_subbands=4, mag_bits=0, phase_bits=3, os_r=1, os_c=1),
        TypeIIConfig(num_beams=2, num_subbands=4, mag_bits=2, phase_bits=5, os_r=1, os_c=1),
        TypeIIConfig(num_beams=8, num_subbands=2, mag_bits=1, phase_bits=1, os_r=1, os_c=1),
        TypeIIConfig(num_beams=4, num_subbands=2, mag_bits=2, phase_bits=3, os_r=2, os_c=2),
    ],
    128: [
        TypeIIConfig(num_beams=8, num_subbands=4, mag_bits=1, phase_bits=2, os_r=1, os_c=1),
        TypeIIConfig(num_beams=8, num_subbands=4, mag_bits=0, phase_bits=3, os_r=1, os_c=1),
        TypeIIConfig(num_beams=4, num_subbands=4, mag_bits=3, phase_bits=4, os_r=1, os_c=1),
        TypeIIConfig(num_beams=8, num_subbands=2, mag_bits=2, phase_bits=4, os_r=1, os_c=1),
        TypeIIConfig(num_beams=4, num_subbands=4, mag_bits=2, phase_bits=5, os_r=1, os_c=1),
    ],
}


def run_task0a(cfg: Dict) -> pd.DataFrame:
    test_x = load_csi_split("data/umi_test.npz")
    held_x = load_csi_split("data/uma_heldout_test.npz")
    snr_db = float(cfg["metrics"]["snr_db"])

    rows = []
    for b, candidates in SWEEP_CANDIDATES.items():
        for c in candidates:
            assert c.total_bits == b, f"{c} has {c.total_bits} != {b}"
            mt, mh = evaluate_codebook_baseline(test_x, held_x, bit_budget=b, snr_db=snr_db, cfg=c)
            rows.append(
                {
                    "bit_budget": b,
                    "L_beams": c.num_beams,
                    "M_subbands": c.num_subbands,
                    "os": f"{c.os_r}x{c.os_c}",
                    "mag_bits": c.mag_bits,
                    "phase_bits": c.phase_bits,
                    "umi_nmse_db": round(mt["nmse_db"], 3),
                    "umi_sgcs": round(mt["sgcs"], 4),
                    "umi_rate": round(mt["rate_bps_hz"], 4),
                    "uma_nmse_db": round(mh["nmse_db"], 3),
                }
            )
    df = pd.DataFrame(rows)
    out = Path("experiments/results/task0a_codebook_sweep.csv")
    out.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(out, index=False)
    print("=== Task 0a: Legacy Type-II Sweep ===")
    print(df.to_string(index=False))
    return df


def run_task0b(cfg: Dict) -> pd.DataFrame:
    device = resolve_device(cfg.get("device", "auto"))
    train_x = load_csi_split("data/umi_train.npz")
    val_x = load_csi_split("data/umi_val.npz")
    test_x = load_csi_split("data/umi_test.npz")
    held_x = load_csi_split("data/uma_heldout_test.npz")

    rows = []
    for b in [16, 64]:
        for epochs, hidden_dim in [(35, 256), (70, 256), (70, 512)]:
            run_cfg = yaml.safe_load(yaml.dump(cfg))
            run_cfg["training"]["epochs"] = epochs
            run_cfg["model"]["hidden_dim"] = hidden_dim
            run_cfg["results"]["raw_dir"] = str(Path(cfg["results"]["raw_dir"]) / "_task0b")
            mt, mh, t_s, conv = train_and_evaluate_two_sided(
                train_x, val_x, test_x, held_x, bit_budget=b, seed=42, cfg=run_cfg, device=device
            )
            gap = conv["final_val_nmse_db"] - conv["final_train_nmse_db"]
            rows.append(
                {
                    "bit_budget": b,
                    "epochs": epochs,
                    "hidden_dim": hidden_dim,
                    "umi_nmse_db": round(mt["nmse_db"], 3),
                    "umi_sgcs": round(mt["sgcs"], 4),
                    "train_nmse_db": round(conv["final_train_nmse_db"], 3),
                    "val_nmse_db": round(conv["final_val_nmse_db"], 3),
                    "val_minus_train_db": round(gap, 3),
                    "time_s": round(t_s, 1),
                }
            )
    df = pd.DataFrame(rows)
    out = Path("experiments/results/task0b_convergence_ablation.csv")
    df.to_csv(out, index=False)
    print("\n=== Task 0b: 2x Epochs & Larger Model Ablation ===")
    print(df.to_string(index=False))
    return df


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="configs/phase0.yaml")
    parser.add_argument("--only", choices=["0a", "0b", "all"], default="all")
    args = parser.parse_args()
    with open(args.config, "r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)
    if args.only in ("0a", "all"):
        run_task0a(cfg)
    if args.only in ("0b", "all"):
        run_task0b(cfg)


if __name__ == "__main__":
    main()
