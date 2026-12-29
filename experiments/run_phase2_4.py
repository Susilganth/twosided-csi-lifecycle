"""End-to-end Phase 2 (gNB Monitor), Phase 3 (Root-Cause Attribution), and Phase 4 (Fallback) benchmark."""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import Dict, List, Tuple

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
import yaml

from src.attribution.attributor import CAUSE_CLASSES, RootCauseAttributor
from src.baselines.codebook_pmi import codebook_reconstruct
from src.channels.deepmimo_csi import load_or_generate_deepmimo_heldout
from src.channels.sionna_csi import generate_csi_sequences, load_csi_split
from src.fallback.controller import FallbackController
from src.faults.injectors import (
    CoarseQuantizationFault,
    DistributionShiftFault,
    LatentBitErrorFault,
    StaleReportFault,
    VersionMismatchFault,
)
from src.metrics.csi_metrics import evaluate_all_metrics
from src.models.two_sided import TwoSidedCSIAutoencoder
from src.monitor.gnb_monitor import GNBMonitor, OBSERVABLE_NAMES
from src.utils import resolve_device, set_seed


def _compute_auroc(y_true: np.ndarray, y_score: np.ndarray) -> float:
    """Compute ROC-AUC using rank-sum (Mann-Whitney U) without external sklearn dependency."""
    pos = y_score[y_true == 1]
    neg = y_score[y_true == 0]
    if len(pos) == 0 or len(neg) == 0:
        return 0.5
    # Pairwise comparison (vectorized)
    diff = pos[:, None] - neg[None, :]
    return float(np.mean((diff > 0) + 0.5 * (diff == 0)))


def _load_model(ckpt: Path, bit_budget: int, hidden_dim: int, device: str) -> TwoSidedCSIAutoencoder:
    m = TwoSidedCSIAutoencoder(bit_budget=bit_budget, hidden_dim=hidden_dim).to(device)
    m.load_state_dict(torch.load(ckpt, map_location=device, weights_only=True))
    m.eval()
    return m


def _encode_decode(model: TwoSidedCSIAutoencoder, x: torch.Tensor, device: str) -> Tuple[torch.Tensor, torch.Tensor]:
    with torch.no_grad():
        bits, _ = model.encode(x.to(device))
        h_hat = model.decode_bits(bits)
    return bits.cpu(), h_hat.cpu()


def _window_scores(mon: GNBMonitor, bits: torch.Tensor, h_hat: torch.Tensor) -> Tuple[np.ndarray, np.ndarray]:
    w = mon.window_size
    z_list, s_list = [], []
    for start in range(0, bits.shape[0] - w + 1, w):
        rep = mon.score_window(bits[start : start + w], h_hat[start : start + w])
        z_list.append([rep.z_scores[k] for k in OBSERVABLE_NAMES])
        s_list.append(rep.anomaly_score)
    return np.asarray(z_list, dtype=np.float64), np.asarray(s_list, dtype=np.float64)


def run_phase2_4(cfg: Dict) -> None:
    set_seed(int(cfg["seed"]), deterministic=bool(cfg.get("deterministic", True)))
    device = resolve_device(cfg.get("device", "auto"))
    hidden_dim = int(cfg["model"]["hidden_dim"])
    snr_db = float(cfg["metrics"]["snr_db"])
    raw_dir = Path(cfg["results"]["raw_dir"])
    plots_dir = Path("experiments/results/plots")
    plots_dir.mkdir(parents=True, exist_ok=True)

    val_x = load_csi_split("data/umi_val.npz")
    test_x = load_csi_split("data/umi_test.npz")
    uma_x = load_csi_split("data/uma_heldout_test.npz")
    dm_x = load_or_generate_deepmimo_heldout(num_samples=len(test_x), seed=int(cfg["seed"]))

    bit_err_inj = LatentBitErrorFault()
    coarse_inj = CoarseQuantizationFault()
    mismatch_inj = VersionMismatchFault()
    shift_inj = DistributionShiftFault()

    # =========================================================================
    # PHASE 2: gNB-Side Monitor Detection across all bit budgets
    # =========================================================================
    p2_rows: List[Dict] = []
    monitors: Dict[int, GNBMonitor] = {}

    for b in [16, 32, 64, 128]:
        m0 = _load_model(raw_dir / f"two_sided_B{b}_seed42.pt", b, hidden_dim, device)
        m_seed = _load_model(raw_dir / f"two_sided_B{b}_seed43.pt", b, hidden_dim, device)
        m_uma = _load_model(raw_dir / f"two_sided_B{b}_umatrained.pt", b, hidden_dim, device)

        val_bits, val_h = _encode_decode(m0, val_x, device)
        mon = GNBMonitor(window_size=16).fit(val_bits, val_h)
        thr = mon.calibrate_threshold(val_bits, val_h, target_fpr=0.05)
        monitors[b] = mon

        te_bits, te_h = _encode_decode(m0, test_x, device)
        _, clean_scores = _window_scores(mon, te_bits, te_h)

        # Build faulted test windows
        scenarios = []
        for ber in [0.01, 0.05, 0.10, 0.20]:
            fb = bit_err_inj.apply(te_bits, {"severity": ber, "mode": "independent", "seed": 42}).value
            with torch.no_grad():
                fh = m0.decode_bits(fb.to(device)).cpu()
            scenarios.append((f"bit_error_indep_ber={ber}", fb, fh))
        for df in [0.25, 0.50, 0.75]:
            fb = coarse_inj.apply(te_bits, {"severity": df, "fill_val": 0.5, "seed": 42}).value
            with torch.no_grad():
                fh = m0.decode_bits(fb.to(device)).cpu()
            scenarios.append((f"coarse_quant_drop={df}", fb, fh))

        # Version mismatch: encoder mismatch (m_seed -> m0) and decoder mismatch (m0 -> m_uma)
        mm_enc = mismatch_inj.apply((m_seed, m0), {"enc_version": "v_seed", "dec_version": "v0", "seed": 42}).value
        fb_mm_e, fh_mm_e = _encode_decode(mm_enc, test_x, device)
        scenarios.append(("version_mismatch_v_seed->v0", fb_mm_e, fh_mm_e))

        mm_dec = mismatch_inj.apply((m0, m_uma), {"enc_version": "v0", "dec_version": "v_uma", "seed": 42}).value
        fb_mm_d, fh_mm_d = _encode_decode(mm_dec, test_x, device)
        scenarios.append(("version_mismatch_v0->v_uma", fb_mm_d, fh_mm_d))

        # Distribution shift: UMa, DeepMIMO, AWGN 0dB
        fb_uma, fh_uma = _encode_decode(m0, uma_x, device)
        scenarios.append(("dist_shift_uma", fb_uma, fh_uma))
        fb_dm, fh_dm = _encode_decode(m0, dm_x, device)
        scenarios.append(("dist_shift_deepmimo", fb_dm, fh_dm))
        x_awgn = shift_inj.apply(test_x, {"mode": "awgn", "severity": 0.0, "seed": 42}).value
        fb_awgn, fh_awgn = _encode_decode(m0, x_awgn, device)
        scenarios.append(("dist_shift_awgn_0dB", fb_awgn, fh_awgn))

        for name, fb, fh in scenarios:
            _, f_scores = _window_scores(mon, fb, fh)
            y_true = np.concatenate([np.zeros(len(clean_scores)), np.ones(len(f_scores))])
            y_score = np.concatenate([clean_scores, f_scores])
            auroc = _compute_auroc(y_true, y_score)
            tpr = float(np.mean(f_scores > thr))
            fpr = float(np.mean(clean_scores > thr))
            p2_rows.append(
                {
                    "bit_budget": b,
                    "fault_scenario": name,
                    "threshold": round(thr, 3),
                    "auroc": round(auroc, 4),
                    "tpr_at_cal_fpr": round(tpr, 4),
                    "test_fpr": round(fpr, 4),
                }
            )

    p2_df = pd.DataFrame(p2_rows)
    p2_df.to_csv("experiments/results/phase2_monitor_detection.csv", index=False)

    # =========================================================================
    # PHASE 3: Root-Cause Attribution & Explainability at B=64
    # =========================================================================
    b_p3 = 64
    m0 = _load_model(raw_dir / f"two_sided_B{b_p3}_seed42.pt", b_p3, hidden_dim, device)
    m_seed = _load_model(raw_dir / f"two_sided_B{b_p3}_seed43.pt", b_p3, hidden_dim, device)
    m_uma = _load_model(raw_dir / f"two_sided_B{b_p3}_umatrained.pt", b_p3, hidden_dim, device)
    mon64 = monitors[b_p3]

    def _build_attr_dataset(base_x: torch.Tensor, shift_x: torch.Tensor, seed_offset: int):
        X_list, y_list, s_list = [], [], []
        b_clean, h_clean = _encode_decode(m0, base_x, device)
        z_c, sc_c = _window_scores(mon64, b_clean, h_clean)
        X_list.append(z_c); s_list.append(sc_c); y_list.extend(["healthy"] * len(z_c))

        # feedback_path: BER 0.05 & 0.15
        for ber in [0.05, 0.15]:
            fb = bit_err_inj.apply(b_clean, {"severity": ber, "mode": "independent", "seed": 100 + seed_offset}).value
            with torch.no_grad():
                fh = m0.decode_bits(fb.to(device)).cpu()
            z_f, sc_f = _window_scores(mon64, fb, fh)
            X_list.append(z_f); s_list.append(sc_f); y_list.extend(["feedback_path"] * len(z_f))

        # encoder: coarse quantization + encoder version mismatch
        for df in [0.25, 0.50]:
            fb = coarse_inj.apply(b_clean, {"severity": df, "fill_val": 0.5, "seed": 200 + seed_offset}).value
            with torch.no_grad():
                fh = m0.decode_bits(fb.to(device)).cpu()
            z_f, sc_f = _window_scores(mon64, fb, fh)
            X_list.append(z_f); s_list.append(sc_f); y_list.extend(["encoder"] * len(z_f))

        mm_enc = mismatch_inj.apply((m_seed, m0), {"enc_version": "v_seed", "dec_version": "v0", "seed": 42}).value
        fb_me, fh_me = _encode_decode(mm_enc, base_x, device)
        z_me, sc_me = _window_scores(mon64, fb_me, fh_me)
        X_list.append(z_me); s_list.append(sc_me); y_list.extend(["encoder"] * len(z_me))

        # decoder: decoder version mismatch (m0 -> m_uma)
        mm_dec = mismatch_inj.apply((m0, m_uma), {"enc_version": "v0", "dec_version": "v_uma", "seed": 42}).value
        fb_md, fh_md = _encode_decode(mm_dec, base_x, device)
        z_md, sc_md = _window_scores(mon64, fb_md, fh_md)
        X_list.append(z_md); s_list.append(sc_md); y_list.extend(["decoder"] * len(z_md))

        # environment: shift_x (UMa in val, DeepMIMO in test) + AWGN 0dB
        fb_sh, fh_sh = _encode_decode(m0, shift_x, device)
        z_sh, sc_sh = _window_scores(mon64, fb_sh, fh_sh)
        X_list.append(z_sh); s_list.append(sc_sh); y_list.extend(["environment"] * len(z_sh))

        x_awgn = shift_inj.apply(base_x, {"mode": "awgn", "severity": 0.0, "seed": 300 + seed_offset}).value
        fb_aw, fh_aw = _encode_decode(m0, x_awgn, device)
        z_aw, sc_aw = _window_scores(mon64, fb_aw, fh_aw)
        X_list.append(z_aw); s_list.append(sc_aw); y_list.extend(["environment"] * len(z_aw))

        return np.vstack(X_list), np.concatenate(s_list), y_list

    X_tr, _, y_tr = _build_attr_dataset(val_x, uma_x, seed_offset=0)
    X_te, sc_te, y_te = _build_attr_dataset(test_x, dm_x, seed_offset=1)

    att = RootCauseAttributor(reg=5.0).fit(X_tr, y_tr, lr=0.1, steps=600)
    preds = []
    sample_explanations: Dict[str, str] = {}
    for i in range(len(X_te)):
        z_dict = {k: float(X_te[i, j]) for j, k in enumerate(OBSERVABLE_NAMES)}
        is_anom = bool(sc_te[i] > mon64.threshold)
        rep = att.predict(z_dict, float(sc_te[i]), is_anom)
        preds.append(rep.predicted_cause)
        if y_te[i] not in sample_explanations and rep.predicted_cause == y_te[i]:
            sample_explanations[y_te[i]] = rep.explanation_text

    conf_mat = pd.crosstab(pd.Series(y_te, name="True"), pd.Series(preds, name="Predicted")).reindex(
        index=CAUSE_CLASSES, columns=CAUSE_CLASSES, fill_value=0
    )
    conf_mat.to_csv("experiments/results/phase3_confusion_matrix.csv")
    overall_acc = float(np.mean([p == t for p, t in zip(preds, y_te)]))

    # =========================================================================
    # PHASE 4: Closed-Loop Fallback Switching Simulation (B=64, 3 seeds, 1280 slots)
    # =========================================================================
    w = 16
    seq_veh_p4 = torch.from_numpy(
        generate_csi_sequences("umi", 160, 6, 0.0005, 15.0, seed=9055, data_cfg=cfg["data"], device=device)
    )
    h_stale_veh, h_cur_veh = StaleReportFault().apply(seq_veh_p4, {"severity": 5, "seed": 42}).value

    train_seeds = [int(s) for s in cfg["training"]["train_seeds"]]
    p4_seed_rows: List[Dict] = []
    tl_df = None

    for s_idx, s in enumerate(train_seeds):
        ms = _load_model(raw_dir / f"two_sided_B{b_p3}_seed{s}.pt", b_p3, hidden_dim, device)
        mon_s = GNBMonitor(window_size=16).fit(*_encode_decode(ms, val_x, device))
        mon_s.calibrate_threshold(*_encode_decode(ms, val_x, device), target_fpr=0.05)

        segments = [
            ("Clean UMi", "clean", test_x[0:160], test_x[0:160]),
            ("Bit Error (BER=0.15)", "ber", test_x[160:320], test_x[160:320]),
            ("Recovery UMi", "clean", test_x[320:480], test_x[320:480]),
            ("Coarse Quant (drop=0.5)", "coarse", test_x[480:640], test_x[480:640]),
            ("Stale Vehicular (k=5)", "stale", h_stale_veh, h_cur_veh),
            ("Version Mismatch (v0->v_seed)", "mismatch", test_x[640:800], test_x[640:800]),
            ("DeepMIMO Shift", "deepmimo", dm_x[0:160], dm_x[0:160]),
            ("Recovery UMi", "clean", test_x[800:960], test_x[800:960]),
        ]

        ctrl = FallbackController(
            enter_threshold=mon_s.threshold,
            exit_threshold=mon_s.threshold * 0.85,
            enter_patience=2,
            exit_patience=3,
        )

        tl_rows: List[Dict] = []
        ai_preds_all, leg_preds_all, mon_preds_all, ora_preds_all, ref_all = [], [], [], [], []
        win_idx = 0
        for seg_name, seg_type, in_x, tgt_x in segments:
            for start in range(0, len(in_x), w):
                wx_in = in_x[start : start + w]
                wx_tgt = tgt_x[start : start + w]
                w_leg = codebook_reconstruct(wx_in, bit_budget=b_p3)
                if seg_type in ("clean", "deepmimo", "stale"):
                    w_bits, w_ai = _encode_decode(ms, wx_in, device)
                elif seg_type == "ber":
                    b_raw, _ = _encode_decode(ms, wx_in, device)
                    w_bits = bit_err_inj.apply(b_raw, {"severity": 0.15, "mode": "independent", "seed": 42 + win_idx}).value
                    with torch.no_grad():
                        w_ai = ms.decode_bits(w_bits.to(device)).cpu()
                elif seg_type == "coarse":
                    b_raw, _ = _encode_decode(ms, wx_in, device)
                    w_bits = coarse_inj.apply(b_raw, {"severity": 0.50, "fill_val": 0.5, "seed": 42 + win_idx}).value
                    with torch.no_grad():
                        w_ai = ms.decode_bits(w_bits.to(device)).cpu()
                elif seg_type == "mismatch":
                    other = m_seed if s != 43 else m0
                    mm_m = mismatch_inj.apply((other, ms), {"enc_version": "v_other", "dec_version": f"v_{s}", "seed": 42}).value
                    w_bits, w_ai = _encode_decode(mm_m, wx_in, device)
                else:
                    raise ValueError(seg_type)

                rep = mon_s.score_window(w_bits, w_ai)
                mode = ctrl.step(rep.anomaly_score)
                w_mon = w_ai if mode == "AI" else w_leg

                m_ai = evaluate_all_metrics(wx_tgt, w_ai, snr_db=snr_db)
                m_leg = evaluate_all_metrics(wx_tgt, w_leg, snr_db=snr_db)
                m_mon = evaluate_all_metrics(wx_tgt, w_mon, snr_db=snr_db)
                w_ora = w_ai if m_ai["nmse_linear"] <= m_leg["nmse_linear"] else w_leg

                ai_preds_all.append(w_ai)
                leg_preds_all.append(w_leg)
                mon_preds_all.append(w_mon)
                ora_preds_all.append(w_ora)
                ref_all.append(wx_tgt)

                if s_idx == 0:
                    tl_rows.append(
                        {
                            "window": win_idx,
                            "regime": seg_name,
                            "anomaly_score": round(rep.anomaly_score, 3),
                            "threshold": round(mon_s.threshold, 3),
                            "active_mode": mode,
                            "ai_nmse_db": round(m_ai["nmse_db"], 3),
                            "legacy_nmse_db": round(m_leg["nmse_db"], 3),
                            "monitor_fallback_nmse_db": round(m_mon["nmse_db"], 3),
                            "ai_rate": round(m_ai["rate_bps_hz"], 4),
                            "legacy_rate": round(m_leg["rate_bps_hz"], 4),
                            "monitor_fallback_rate": round(m_mon["rate_bps_hz"], 4),
                        }
                    )
                win_idx += 1

        if s_idx == 0:
            tl_df = pd.DataFrame(tl_rows)
            tl_df.to_csv("experiments/results/phase4_timeline.csv", index=False)

        ref_t = torch.cat(ref_all, dim=0)
        for pol_name, est_list in [
            ("always_ai", ai_preds_all),
            ("always_legacy", leg_preds_all),
            ("monitor_fallback", mon_preds_all),
            ("oracle_fallback", ora_preds_all),
        ]:
            est_t = torch.cat(est_list, dim=0)
            m = evaluate_all_metrics(ref_t, est_t, snr_db=snr_db)
            p4_seed_rows.append(
                {
                    "policy": pol_name,
                    "seed": s,
                    "nmse_db": m["nmse_db"],
                    "sgcs": m["sgcs"],
                    "rate_bps_hz": m["rate_bps_hz"],
                    "genie_rate_bps_hz": m["genie_rate_bps_hz"],
                    "num_switches": ctrl.num_switches if pol_name == "monitor_fallback" else 0,
                }
            )

    p4_raw = pd.DataFrame(p4_seed_rows)
    p4_df = (
        p4_raw.groupby("policy", sort=False, as_index=False)
        .agg(
            nmse_db_mean=("nmse_db", "mean"),
            nmse_db_std=("nmse_db", "std"),
            sgcs_mean=("sgcs", "mean"),
            sgcs_std=("sgcs", "std"),
            rate_mean=("rate_bps_hz", "mean"),
            rate_std=("rate_bps_hz", "std"),
            genie_rate=("genie_rate_bps_hz", "mean"),
            switches_mean=("num_switches", "mean"),
        )
        .round(4)
    )
    p4_df["nmse_db_mean"] = p4_df["nmse_db_mean"].round(3)
    p4_df["nmse_db_std"] = p4_df["nmse_db_std"].round(3)
    p4_df.to_csv("experiments/results/phase4_fallback_summary.csv", index=False)

    # =========================================================================
    # PLOTS FOR PHASES 2, 3, 4
    # =========================================================================
    # Plot 1: Phase 2 Monitor AUROC bar chart
    fig, ax = plt.subplots(figsize=(11, 4.8), constrained_layout=True)
    piv2 = p2_df.pivot(index="fault_scenario", columns="bit_budget", values="auroc")
    piv2.plot(kind="bar", ax=ax, width=0.75)
    ax.axhline(0.9, color="black", linestyle="--", lw=1.0, label="0.90 AUROC")
    ax.set_ylim(0.4, 1.05)
    ax.set_ylabel("Detection AUROC (gNB Observables Only)")
    ax.set_title("Phase 2: gNB-Side Fault Monitor Detection AUROC Across Bit Budgets")
    ax.tick_params(axis="x", rotation=30)
    ax.grid(True, alpha=0.3)
    fig.savefig(plots_dir / "phase2_monitor_auroc.png", dpi=200)
    plt.close(fig)

    # Plot 2: Phase 3 Attribution Confusion Matrix
    fig, ax = plt.subplots(figsize=(6.4, 5.4), constrained_layout=True)
    im = ax.imshow(conf_mat.values, cmap="Blues")
    ax.set_xticks(range(len(CAUSE_CLASSES)))
    ax.set_xticklabels(CAUSE_CLASSES, rotation=20)
    ax.set_yticks(range(len(CAUSE_CLASSES)))
    ax.set_yticklabels(CAUSE_CLASSES)
    ax.set_xlabel("Predicted Root Cause")
    ax.set_ylabel("True Root Cause")
    ax.set_title(f"Phase 3: Root-Cause Attribution (B=64, Acc={overall_acc*100:.1f}%)")
    thresh_col = conf_mat.values.max() / 2.0
    for i in range(len(CAUSE_CLASSES)):
        for j in range(len(CAUSE_CLASSES)):
            v = conf_mat.values[i, j]
            ax.text(j, i, str(v), ha="center", va="center", color="white" if v > thresh_col else "black", fontweight="bold")
    fig.colorbar(im, ax=ax)
    fig.savefig(plots_dir / "phase3_attribution_confusion.png", dpi=200)
    plt.close(fig)

    # Plot 3: Phase 4 Closed-Loop Timeline
    fig, axes = plt.subplots(3, 1, figsize=(13, 8.2), sharex=True, constrained_layout=True)
    xs = tl_df["window"].values
    axes[0].plot(xs, tl_df["anomaly_score"], color="#D95319", lw=1.8, label="gNB Anomaly Score")
    axes[0].axhline(mon64.threshold, color="black", linestyle="--", lw=1.2, label=f"Enter Threshold ({mon64.threshold:.2f})")
    axes[0].set_ylabel("Anomaly Score")
    axes[0].set_title("Phase 4: Closed-Loop gNB Monitor, Hysteresis Fallback & CSI Performance (B=64)")
    axes[0].legend(fontsize=8)
    axes[0].grid(True, alpha=0.3)

    axes[1].plot(xs, tl_df["ai_nmse_db"], color="#0072BD", alpha=0.5, lw=1.4, label="Always AI")
    axes[1].plot(xs, tl_df["legacy_nmse_db"], color="#77AC30", alpha=0.7, linestyle="--", lw=1.4, label="Always Legacy Type-II")
    axes[1].plot(xs, tl_df["monitor_fallback_nmse_db"], color="#A2142F", lw=2.0, label="Monitor + Fallback")
    axes[1].set_ylabel("NMSE (dB)")
    axes[1].legend(fontsize=8)
    axes[1].grid(True, alpha=0.3)

    axes[2].plot(xs, tl_df["ai_rate"], color="#0072BD", alpha=0.5, lw=1.4, label="Always AI")
    axes[2].plot(xs, tl_df["legacy_rate"], color="#77AC30", alpha=0.7, linestyle="--", lw=1.4, label="Always Legacy Type-II")
    axes[2].plot(xs, tl_df["monitor_fallback_rate"], color="#A2142F", lw=2.0, label="Monitor + Fallback")
    axes[2].set_ylabel("Rate (bps/Hz @ 10 dB)")
    axes[2].set_xlabel("Time Window Index (16 slots/window; 80 windows = 1,280 slots)")
    axes[2].legend(fontsize=8)
    axes[2].grid(True, alpha=0.3)

    # Regime transition lines
    for bnd, lbl in [(0, "Clean"), (10, "BER=0.15"), (20, "Clean"), (30, "Coarse"), (40, "Stale15m/s"), (50, "Mismatch"), (60, "DeepMIMO"), (70, "Clean")]:
        for ax in axes:
            ax.axvline(bnd, color="gray", linestyle=":", lw=1.0)
        axes[0].text(bnd + 0.5, axes[0].get_ylim()[1] * 0.88, lbl, fontsize=7.5, fontweight="bold", color="#333333")

    fig.savefig(plots_dir / "phase4_closed_loop_timeline.png", dpi=200)
    plt.close(fig)

    # Write Phase 2-4 Markdown Summary
    md_lines = [
        "# Phases 2–4 Lifecycle Management Summary",
        "",
        "## Phase 2: gNB-Side Monitor Detection (AUROC & TPR @ 5% Calibrated FPR)",
        f"Window size `W=16` reports, calibrated on `umi_val.npz` only (`target_fpr=0.05`).",
        "",
        p2_df[p2_df["bit_budget"] == 64].to_string(index=False),
        "",
        "## Phase 3: Root-Cause Attribution & Explainability (`B=64`)",
        f"- **Overall Held-Out Attribution Accuracy:** `{overall_acc*100:.2f}%`",
        "- **Sample Explanations:**",
    ]
    for k, txt in sample_explanations.items():
        md_lines.append(f"  - **{k}:** {txt}")
    md_lines.extend(
        [
            "",
            "## Phase 4: Closed-Loop Fallback Evaluation (`B=64`, 3 seeds, 1,280 slots across 8 regimes)",
            "",
            "| policy | nmse_db_mean | nmse_db_std | sgcs_mean | rate_mean | rate_std | genie_rate | switches_mean |",
            "| --- | --- | --- | --- | --- | --- | --- | --- |",
        ]
    )
    for _, r in p4_df.iterrows():
        md_lines.append(
            f"| {r['policy']} | {r['nmse_db_mean']} | {r['nmse_db_std']} | {r['sgcs_mean']} | {r['rate_mean']} | {r['rate_std']} | {r['genie_rate']} | {r['switches_mean']} |"
        )
    Path("experiments/results/phase2_4_summary.md").write_text("\n".join(md_lines) + "\n", encoding="utf-8")

    print("=== Phase 3 Attribution Accuracy (B=64):", f"{overall_acc*100:.2f}% ===")
    print("=== Phase 4 Fallback Summary ===")
    print(p4_df.to_string(index=False))


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="configs/phase0.yaml")
    args = parser.parse_args()
    with open(args.config, "r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)
    run_phase2_4(cfg)


if __name__ == "__main__":
    main()
