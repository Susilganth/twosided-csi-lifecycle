"""One-command Phase 0 pipeline: data generation, multi-seed training, evaluation, and summary export."""

from __future__ import annotations

import argparse
import platform
import time
from pathlib import Path
from typing import Dict, List

import numpy as np
import pandas as pd
import sionna
import torch
import yaml

from src.baselines.codebook_pmi import evaluate_codebook_baseline
from src.channels.sionna_csi import generate_all_splits, load_csi_split
from src.models.train_two_sided import train_and_evaluate_two_sided
from src.utils import resolve_device


def _to_markdown_table(df: pd.DataFrame) -> str:
    headers = list(df.columns)
    lines = [
        "| " + " | ".join(headers) + " |",
        "| " + " | ".join(["---"] * len(headers)) + " |",
    ]
    for _, row in df.iterrows():
        lines.append("| " + " | ".join(str(row[h]) for h in headers) + " |")
    return "\n".join(lines)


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
    train_seeds = [int(s) for s in cfg["training"]["train_seeds"]]

    raw_rows: List[Dict] = []
    conv_rows: List[Dict] = []

    for b in bit_budgets:
        for s in train_seeds:
            ai_test, ai_held, ai_time_s, conv = train_and_evaluate_two_sided(
                train_x=train_x,
                val_x=val_x,
                test_x=test_x,
                heldout_x=heldout_x,
                bit_budget=b,
                seed=s,
                cfg=cfg,
                device=device,
            )
            conv_rows.append({"bit_budget": b, "seed": s, **conv})
            for split_name, m in [("umi_test", ai_test), ("uma_heldout", ai_held)]:
                raw_rows.append(
                    {
                        "method": "two_sided_ai",
                        "split": split_name,
                        "bit_budget": b,
                        "seed": s,
                        "nmse_linear": m["nmse_linear"],
                        "nmse_db": m["nmse_db"],
                        "sgcs": m["sgcs"],
                        "rate_bps_hz": m["rate_bps_hz"],
                        "genie_rate_bps_hz": m["genie_rate_bps_hz"],
                        "train_time_s": ai_time_s,
                    }
                )

        cb_test, cb_held = evaluate_codebook_baseline(
            test_x=test_x,
            heldout_x=heldout_x,
            bit_budget=b,
            snr_db=snr_db,
            n_rows=bs_rows,
            n_cols=bs_cols,
        )
        for split_name, m in [("umi_test", cb_test), ("uma_heldout", cb_held)]:
            raw_rows.append(
                {
                    "method": "legacy_codebook_pmi",
                    "split": split_name,
                    "bit_budget": b,
                    "seed": 0,
                    "nmse_linear": m["nmse_linear"],
                    "nmse_db": m["nmse_db"],
                    "sgcs": m["sgcs"],
                    "rate_bps_hz": m["rate_bps_hz"],
                    "genie_rate_bps_hz": m["genie_rate_bps_hz"],
                    "train_time_s": 0.0,
                }
            )

    raw_dir = Path(cfg["results"]["raw_dir"])
    raw_dir.mkdir(parents=True, exist_ok=True)
    raw_df = pd.DataFrame(raw_rows)
    raw_df.to_csv(raw_dir / "phase0_per_seed.csv", index=False)

    conv_df = pd.DataFrame(conv_rows)
    conv_df.to_csv(raw_dir / "phase0_convergence.csv", index=False)

    # Aggregate mean +/- std across seeds
    summary_rows: List[Dict] = []
    for (method, split_name, b), grp in raw_df.groupby(["method", "split", "bit_budget"], sort=False):
        summary_rows.append(
            {
                "method": method,
                "split": split_name,
                "bit_budget": int(b),
                "n_seeds": len(grp),
                "nmse_db_mean": round(float(grp["nmse_db"].mean()), 3),
                "nmse_db_std": round(float(grp["nmse_db"].std(ddof=0)), 3),
                "sgcs_mean": round(float(grp["sgcs"].mean()), 4),
                "sgcs_std": round(float(grp["sgcs"].std(ddof=0)), 4),
                "rate_mean": round(float(grp["rate_bps_hz"].mean()), 4),
                "rate_std": round(float(grp["rate_bps_hz"].std(ddof=0)), 4),
                "genie_rate": round(float(grp["genie_rate_bps_hz"].mean()), 4),
                "train_time_s_mean": round(float(grp["train_time_s"].mean()), 2),
                "device": device,
            }
        )

    total_time_s = time.perf_counter() - t_start
    df = pd.DataFrame(summary_rows)

    csv_path = Path(cfg["results"]["summary_csv"])
    md_path = Path(cfg["results"]["summary_md"])
    csv_path.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(csv_path, index=False)

    conv_summary = (
        conv_df.groupby("bit_budget", as_index=False)
        .agg(
            epochs=("epochs", "first"),
            best_epoch_mean=("best_epoch", "mean"),
            init_train_nmse_db=("init_train_nmse_db", "mean"),
            final_train_nmse_db=("final_train_nmse_db", "mean"),
            init_val_nmse_db=("init_val_nmse_db", "mean"),
            final_val_nmse_db=("final_val_nmse_db", "mean"),
            best_val_nmse_db=("best_val_nmse_db", "mean"),
        )
        .round(3)
    )

    gpu_name = torch.cuda.get_device_name(0) if torch.cuda.is_available() else "None"
    md_lines = [
        "# Phase 0 Hardened Baseline Summary",
        "",
        "## Run Metadata",
        f"- **OS / Python:** {platform.platform()} / Python {platform.python_version()}",
        f"- **PyTorch:** `{torch.__version__}` | **Sionna:** `{sionna.__version__}`",
        f"- **Device Used:** `{device}` (GPU: `{gpu_name}`)",
        f"- **Dataset Sizes:** train=`{len(train_x)}`, val=`{len(val_x)}`, test=`{len(test_x)}`, heldout=`{len(heldout_x)}`",
        f"- **Training Seeds:** `{train_seeds}` (`epochs={cfg['training']['epochs']}`, `batch_size={cfg['training']['batch_size']}`)",
        f"- **Nominal Per-Subcarrier SNR:** `{snr_db} dB`",
        f"- **Data Load/Gen Time:** `{data_time_s:.2f}s` | **Total Pipeline Time:** `{total_time_s:.2f}s`",
        "",
        "## Results (Mean ± Std Across Seeds)",
        "",
        _to_markdown_table(df),
        "",
        "## Convergence Summary (Two-Sided AI, Mean Across Seeds)",
        "",
        _to_markdown_table(conv_summary),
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
