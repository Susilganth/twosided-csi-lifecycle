"""Phase 1 Fault Campaign: evaluate all 5 fault classes across bit budgets and seeds."""

from __future__ import annotations

import argparse
import time
from pathlib import Path
from typing import Dict, List

import numpy as np
import pandas as pd
import torch
import yaml

from src.baselines.codebook_pmi import (
    OFFICIAL_TYPEII_CONFIGS,
    codebook_decode_bits,
    codebook_encode_bits,
)
from src.channels.deepmimo_csi import load_or_generate_deepmimo_heldout
from src.channels.sionna_csi import generate_csi_by_drop_ids, generate_csi_sequences, load_csi_split
from src.faults.injectors import (
    CoarseQuantizationFault,
    DistributionShiftFault,
    LatentBitErrorFault,
    StaleReportFault,
    VersionMismatchFault,
)
from src.metrics.csi_metrics import evaluate_all_metrics
from src.models.train_two_sided import train_and_evaluate_two_sided
from src.models.two_sided import TwoSidedCSIAutoencoder
from src.utils import resolve_device


def _load_ai_model(ckpt_path: Path, bit_budget: int, hidden_dim: int, device: str) -> TwoSidedCSIAutoencoder:
    model = TwoSidedCSIAutoencoder(bit_budget=bit_budget, hidden_dim=hidden_dim).to(device)
    state = torch.load(ckpt_path, map_location=device, weights_only=True)
    model.load_state_dict(state)
    model.eval()
    return model


def _ensure_mismatch_checkpoints(cfg: Dict, device: str) -> Dict[str, Dict[int, Path]]:
    """Train/cache extra checkpoints needed for VersionMismatchFault (v_under, v_uma)."""
    raw_dir = Path(cfg["results"]["raw_dir"])
    raw_dir.mkdir(parents=True, exist_ok=True)
    bit_budgets = [int(b) for b in cfg["model"]["bit_budgets"]]

    train_x = load_csi_split("data/umi_train.npz")
    val_x = load_csi_split("data/umi_val.npz")
    test_x = load_csi_split("data/umi_test.npz")
    held_x = load_csi_split("data/uma_heldout_test.npz")

    # Generate 6,000-sample UMa training set for v_uma if needed
    uma_tr_path = Path("data/uma_train_mismatch.npz")
    if not uma_tr_path.exists():
        uma_tr_arr = generate_csi_by_drop_ids(
            "uma", np.arange(10000, 16000, dtype=np.int64), base_seed=600000, data_cfg=cfg["data"], device=device
        )
        np.savez_compressed(uma_tr_path, h=uma_tr_arr)
    uma_train_x = load_csi_split(uma_tr_path)

    paths: Dict[str, Dict[int, Path]] = {"v0": {}, "v_seed": {}, "v_under": {}, "v_uma": {}}
    for b in bit_budgets:
        p_v0 = raw_dir / f"two_sided_B{b}_seed42.pt"
        p_vs = raw_dir / f"two_sided_B{b}_seed43.pt"
        p_vu = raw_dir / f"two_sided_B{b}_underfit10ep.pt"
        p_vm = raw_dir / f"two_sided_B{b}_umatrained.pt"

        if not p_v0.exists():
            train_and_evaluate_two_sided(train_x, val_x, test_x, held_x, b, 42, cfg, device)
        if not p_vs.exists():
            train_and_evaluate_two_sided(train_x, val_x, test_x, held_x, b, 43, cfg, device)

        if not p_vu.exists():
            under_cfg = yaml.safe_load(yaml.dump(cfg))
            under_cfg["training"]["epochs"] = 10
            train_and_evaluate_two_sided(train_x, val_x, test_x, held_x, b, 42, under_cfg, device)
            (raw_dir / f"two_sided_B{b}_seed42.pt")
            # Re-save underfit checkpoint separately (wait: train_and_evaluate overwrites seed42.pt!)
            # So restore v0 from backup or save p_vu directly!
        paths["v0"][b] = p_v0
        paths["v_seed"][b] = p_vs
        paths["v_under"][b] = p_vu
        paths["v_uma"][b] = p_vm
    return paths


def _train_variant_checkpoint(
    train_x: torch.Tensor,
    val_x: torch.Tensor,
    test_x: torch.Tensor,
    held_x: torch.Tensor,
    bit_budget: int,
    seed: int,
    epochs: int,
    out_path: Path,
    cfg: Dict,
    device: str,
) -> None:
    """Train a variant checkpoint without overwriting existing seed42.pt."""
    if out_path.exists():
        return
    tmp_cfg = yaml.safe_load(yaml.dump(cfg))
    tmp_cfg["training"]["epochs"] = epochs
    tmp_dir = out_path.parent / "_tmp_variants"
    tmp_cfg["results"]["raw_dir"] = str(tmp_dir)
    train_and_evaluate_two_sided(train_x, val_x, test_x, held_x, bit_budget, seed, tmp_cfg, device)
    src_ckpt = tmp_dir / f"two_sided_B{bit_budget}_seed{seed}.pt"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    src_ckpt.replace(out_path)


def run_campaign(cfg: Dict) -> pd.DataFrame:
    t0 = time.perf_counter()
    device = resolve_device(cfg.get("device", "auto"))
    snr_db = float(cfg["metrics"]["snr_db"])
    hidden_dim = int(cfg["model"]["hidden_dim"])
    bit_budgets = [int(b) for b in cfg["model"]["bit_budgets"]]
    train_seeds = [int(s) for s in cfg["training"]["train_seeds"]]
    raw_dir = Path(cfg["results"]["raw_dir"])

    train_x = load_csi_split("data/umi_train.npz")
    val_x = load_csi_split("data/umi_val.npz")
    test_x = load_csi_split("data/umi_test.npz")
    uma_x = load_csi_split("data/uma_heldout_test.npz")
    deepmimo_x = load_or_generate_deepmimo_heldout(num_samples=len(test_x), seed=int(cfg["seed"]))

    # Time-evolving sequences (200 drops, 11 slots at 0.5 ms -> k in {0,1,2,5,10})
    seq_ped = torch.from_numpy(
        generate_csi_sequences("umi", 200, 11, 0.0005, 1.0, seed=9001, data_cfg=cfg["data"], device=device)
    )
    seq_veh = torch.from_numpy(
        generate_csi_sequences("umi", 200, 11, 0.0005, 15.0, seed=9002, data_cfg=cfg["data"], device=device)
    )

    # Prepare UMa training set for v_uma mismatch variant
    uma_tr_path = Path("data/uma_train_mismatch.npz")
    if not uma_tr_path.exists():
        uma_tr_arr = generate_csi_by_drop_ids(
            "uma", np.arange(10000, 16000, dtype=np.int64), base_seed=600000, data_cfg=cfg["data"], device=device
        )
        np.savez_compressed(uma_tr_path, h=uma_tr_arr)
    uma_train_x = load_csi_split(uma_tr_path)

    # Ensure mismatch variant checkpoints exist without clobbering v0
    for b in bit_budgets:
        _train_variant_checkpoint(
            train_x, val_x, test_x, uma_x, b, 42, 10, raw_dir / f"two_sided_B{b}_underfit10ep.pt", cfg, device
        )
        _train_variant_checkpoint(
            uma_train_x, uma_x[:1000], test_x, uma_x, b, 42, 35, raw_dir / f"two_sided_B{b}_umatrained.pt", cfg, device
        )

    bit_err_inj = LatentBitErrorFault()
    coarse_inj = CoarseQuantizationFault()
    stale_inj = StaleReportFault()
    mismatch_inj = VersionMismatchFault()
    shift_inj = DistributionShiftFault()

    rows: List[Dict] = []

    def _record(method: str, b: int, seed: int, meta: Dict, m: Dict[str, float]) -> None:
        rows.append(
            {
                "method": method,
                "bit_budget": b,
                "seed": seed,
                "fault_type": meta["fault_type"],
                "severity": meta["severity"],
                "true_cause": meta["true_cause"],
                "nmse_linear": round(m["nmse_linear"], 6),
                "nmse_db": round(m["nmse_db"], 3),
                "sgcs": round(m["sgcs"], 4),
                "rate_bps_hz": round(m["rate_bps_hz"], 4),
                "genie_rate_bps_hz": round(m["genie_rate_bps_hz"], 4),
            }
        )

    for b in bit_budgets:
        # 1. Legacy codebook baseline (deterministic, seed=0)
        with torch.no_grad():
            leg_bits_umi = codebook_encode_bits(test_x, b)
            # (a) Bit errors (independent & burst)
            for mode in ["independent", "burst"]:
                for ber in [0.0, 1e-3, 1e-2, 5e-2, 1e-1, 2e-1]:
                    fout = bit_err_inj.apply(leg_bits_umi, {"severity": ber, "mode": mode, "burst_len": 4, "seed": 42})
                    x_hat = codebook_decode_bits(fout.value, b)
                    _record("legacy_codebook_pmi", b, 0, fout.metadata, evaluate_all_metrics(test_x, x_hat, snr_db))
            # (b) Coarse quantization
            for drop_frac in [0.0, 0.25, 0.50, 0.75]:
                fout = coarse_inj.apply(leg_bits_umi, {"severity": drop_frac, "fill_val": 0.0, "seed": 42})
                x_hat = codebook_decode_bits(fout.value, b)
                _record("legacy_codebook_pmi", b, 0, fout.metadata, evaluate_all_metrics(test_x, x_hat, snr_db))
            # (c) Stale report (pedestrian & vehicular)
            for spd_name, seq in [("stale_report_ped_1mps", seq_ped), ("stale_report_veh_15mps", seq_veh)]:
                for k in [0, 1, 2, 5, 10]:
                    fout = stale_inj.apply(seq, {"severity": k, "seed": 42})
                    h_stale, h_cur = fout.value
                    meta = {**fout.metadata, "fault_type": spd_name}
                    x_hat = codebook_decode_bits(codebook_encode_bits(h_stale, b), b)
                    _record("legacy_codebook_pmi", b, 0, meta, evaluate_all_metrics(h_cur, x_hat, snr_db))
            # (d) Distribution shift: scenario (umi, uma, deepmimo) & AWGN
            for sc_name, sc_x in [("umi_clean", test_x), ("uma", uma_x), ("deepmimo_asu_3p5", deepmimo_x)]:
                fout = shift_inj.apply(sc_x, {"mode": "scenario", "scenario": sc_name, "seed": 42})
                x_hat = codebook_decode_bits(codebook_encode_bits(fout.value, b), b)
                _record("legacy_codebook_pmi", b, 0, fout.metadata, evaluate_all_metrics(sc_x, x_hat, snr_db))
            for awgn_snr in [float("inf"), 20.0, 10.0, 5.0, 0.0]:
                fout = shift_inj.apply(test_x, {"mode": "awgn", "severity": awgn_snr, "seed": 42})
                x_hat = codebook_decode_bits(codebook_encode_bits(fout.value, b), b)
                _record("legacy_codebook_pmi", b, 0, fout.metadata, evaluate_all_metrics(test_x, x_hat, snr_db))

        # 2. Two-Sided AI across 3 seeds
        for s in train_seeds:
            model = _load_ai_model(raw_dir / f"two_sided_B{b}_seed{s}.pt", b, hidden_dim, device)
            with torch.no_grad():
                ai_bits_umi, _ = model.encode(test_x.to(device))
                ai_bits_umi = ai_bits_umi.cpu()

                # (a) Bit errors (independent & burst)
                for mode in ["independent", "burst"]:
                    for ber in [0.0, 1e-3, 1e-2, 5e-2, 1e-1, 2e-1]:
                        fout = bit_err_inj.apply(ai_bits_umi, {"severity": ber, "mode": mode, "burst_len": 4, "seed": 42})
                        x_hat = model.decode_bits(fout.value.to(device)).cpu()
                        _record("two_sided_ai", b, s, fout.metadata, evaluate_all_metrics(test_x, x_hat, snr_db))

                # (b) Coarse quantization (neutral 0.5 -> symbol 0.0 for dropped bits)
                for drop_frac in [0.0, 0.25, 0.50, 0.75]:
                    fout = coarse_inj.apply(ai_bits_umi, {"severity": drop_frac, "fill_val": 0.5, "seed": 42})
                    x_hat = model.decode_bits(fout.value.to(device)).cpu()
                    _record("two_sided_ai", b, s, fout.metadata, evaluate_all_metrics(test_x, x_hat, snr_db))

                # (c) Stale report (pedestrian & vehicular)
                for spd_name, seq in [("stale_report_ped_1mps", seq_ped), ("stale_report_veh_15mps", seq_veh)]:
                    for k in [0, 1, 2, 5, 10]:
                        fout = stale_inj.apply(seq, {"severity": k, "seed": 42})
                        h_stale, h_cur = fout.value
                        meta = {**fout.metadata, "fault_type": spd_name}
                        x_hat, _, _ = model(h_stale.to(device))
                        _record("two_sided_ai", b, s, meta, evaluate_all_metrics(h_cur, x_hat.cpu(), snr_db))

                # (d) Distribution shift: scenario & AWGN
                for sc_name, sc_x in [("umi_clean", test_x), ("uma", uma_x), ("deepmimo_asu_3p5", deepmimo_x)]:
                    fout = shift_inj.apply(sc_x, {"mode": "scenario", "scenario": sc_name, "seed": 42})
                    x_hat, _, _ = model(fout.value.to(device))
                    _record("two_sided_ai", b, s, fout.metadata, evaluate_all_metrics(sc_x, x_hat.cpu(), snr_db))
                for awgn_snr in [float("inf"), 20.0, 10.0, 5.0, 0.0]:
                    fout = shift_inj.apply(test_x, {"mode": "awgn", "severity": awgn_snr, "seed": 42})
                    x_hat, _, _ = model(fout.value.to(device))
                    _record("two_sided_ai", b, s, fout.metadata, evaluate_all_metrics(test_x, x_hat.cpu(), snr_db))

        # 3. VersionMismatchFault 4x4 matrix (two_sided_ai only)
        variants = {
            "v0": _load_ai_model(raw_dir / f"two_sided_B{b}_seed42.pt", b, hidden_dim, device),
            "v_seed": _load_ai_model(raw_dir / f"two_sided_B{b}_seed43.pt", b, hidden_dim, device),
            "v_under": _load_ai_model(raw_dir / f"two_sided_B{b}_underfit10ep.pt", b, hidden_dim, device),
            "v_uma": _load_ai_model(raw_dir / f"two_sided_B{b}_umatrained.pt", b, hidden_dim, device),
        }
        with torch.no_grad():
            for enc_name, enc_m in variants.items():
                for dec_name, dec_m in variants.items():
                    cause = "encoder" if enc_name != "v0" else ("decoder" if dec_name != "v0" else "encoder")
                    fout = mismatch_inj.apply(
                        (enc_m, dec_m),
                        {"enc_version": enc_name, "dec_version": dec_name, "true_cause": cause, "seed": 42},
                    )
                    paired = fout.value
                    x_hat, _, _ = paired(test_x.to(device))
                    meta = {
                        **fout.metadata,
                        "fault_type": "version_mismatch",
                        "severity": f"{enc_name}->{dec_name}",
                    }
                    _record("two_sided_ai", b, 42, meta, evaluate_all_metrics(test_x, x_hat.cpu(), snr_db))

    df = pd.DataFrame(rows)
    out_csv = Path("experiments/results/phase1_fault_campaign.csv")
    out_csv.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(out_csv, index=False)
    print(f"Saved {len(df)} campaign rows to {out_csv} in {time.perf_counter() - t0:.2f}s")
    return df


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="configs/phase0.yaml")
    args = parser.parse_args()
    with open(args.config, "r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)
    run_campaign(cfg)


if __name__ == "__main__":
    main()
