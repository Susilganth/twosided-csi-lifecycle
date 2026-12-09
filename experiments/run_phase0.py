"""One-command Phase 0 pipeline: data generation, training, evaluation, and summary export."""

from __future__ import annotations

import argparse
import platform
import time
from pathlib import Path
from typing import Dict, List

import pandas as pd
import sionna
import torch
import yaml

from src.baselines.codebook_pmi import evaluate_codebook_baseline
from src.channels.sionna_csi import generate_all_splits, load_csi_split
from src.models.train_two_sided import train_and_evaluate_two_sided
from src.utils import resolve_device


def run_phase0(cfg: Dict, regen_data: bool = False) -> pd.DataFrame:
    device = resolve_device(cfg.get("device", "auto"))
    t_start = time.perf_counter()

    t_data0 = time.perf_counter()
    paths = generate_all_splits(cfg, force=regen_data)
    train_x = load_csi_split(paths["train"])
    val_x = load_csi_split(paths["val"])
    test_x = load_csi_split(paths["test"])
    heldout_x = load_csi_split(paths["heldout_test"])
    data_time_s = time.perf_counter() - t_data0

    snr_db = float(cfg["metrics"]["snr_db"])
    bs_rows = int(cfg["data"]["bs_rows"])
    bs_cols = int(cfg["data"]["bs_cols"])
    bit_budgets = [int(b) for b in cfg["model"]["bit_budgets"]]

    rows: List[Dict] = []
    for b in bit_budgets:
        ai_test, ai_held, ai_time_s = train_and_evaluate_two_sided(
            train_x=train_x,
            val_x=val_x,
            test_x=test_x,
            heldout_x=heldout_x,
            bit_budget=b,
            cfg=cfg,
            device=device,
        )
        cb_test, cb_held = evaluate_codebook_baseline(
            test_x=test_x,
            heldout_x=heldout_x,
            bit_budget=b,
            snr_db=snr_db,
            n_rows=bs_rows,
            n_cols=bs_cols,
        )

        for method, split_name, m, rt in [
            ("two_sided_ai", "umi_test", ai_test, ai_time_s),
            ("two_sided_ai", "uma_heldout", ai_held, ai_time_s),
            ("legacy_codebook_pmi", "umi_test", cb_test, 0.0),
            ("legacy_codebook_pmi", "uma_heldout", cb_held, 0.0),
        ]:
            rows.append(
                {
                    "method": method,
                    "split": split_name,
                    "bit_budget": b,
                    "nmse_linear": round(m["nmse_linear"], 6),
                    "nmse_db": round(m["nmse_db"], 3),
                    "sgcs": round(m["sgcs"], 4),
                    "rate_bps_hz": round(m["rate_bps_hz"], 4),
                    "genie_rate_bps_hz": round(m["genie_rate_bps_hz"], 4),
                    "train_time_s": round(rt, 2),
                    "device": device,
                    "seed": int(cfg["seed"]),
                }
            )

    total_time_s = time.perf_counter() - t_start
    df = pd.DataFrame(rows)

    csv_path = Path(cfg["results"]["summary_csv"])
    md_path = Path(cfg["results"]["summary_md"])
    csv_path.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(csv_path, index=False)

    headers = list(df.columns)
    table_lines = [
        "| " + " | ".join(headers) + " |",
        "| " + " | ".join(["---"] * len(headers)) + " |",
    ]
    for _, row in df.iterrows():
        table_lines.append("| " + " | ".join(str(row[h]) for h in headers) + " |")

    gpu_name = torch.cuda.get_device_name(0) if torch.cuda.is_available() else "None"
    md_lines = [
        "# Phase 0 Baseline Summary",
        "",
        "## Run Metadata",
        f"- **OS / Python:** {platform.platform()} / Python {platform.python_version()}",
        f"- **PyTorch:** `{torch.__version__}` | **Sionna:** `{sionna.__version__}`",
        f"- **Device Used:** `{device}` (GPU: `{gpu_name}`)",
        f"- **Seed:** `{cfg['seed']}` (`deterministic={cfg.get('deterministic', True)}`)",
        f"- **Data Load/Gen Time:** `{data_time_s:.2f}s` | **Total Pipeline Time:** `{total_time_s:.2f}s`",
        "",
        "## Results (NMSE, SGCS, Achievable Rate @ 10 dB SNR)",
        "",
        *table_lines,
        "",
    ]
    md_path.write_text("\n".join(md_lines), encoding="utf-8")
    return df


def main() -> None:
    parser = argparse.ArgumentParser(description="Run full Phase 0 reproducible baseline.")
    parser.add_argument("--config", type=str, default="configs/phase0.yaml")
    parser.add_argument("--device", type=str, default=None, help="Override config device (auto|cpu|cuda)")
    parser.add_argument("--regen-data", action="store_true", help="Force regeneration of CSI splits")
    args = parser.parse_args()

    with open(args.config, "r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)
    if args.device is not None:
        cfg["device"] = args.device

    df = run_phase0(cfg, regen_data=args.regen_data)
    print(df.to_string(index=False))


if __name__ == "__main__":
    main()
