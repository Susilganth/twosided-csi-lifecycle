"""Generate pictorial architecture diagrams, MATLAB-style publication plots, and CSI visual comparisons."""

from __future__ import annotations

from pathlib import Path
import glob
import numpy as np
import pandas as pd
import torch
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch

from src.baselines.codebook_pmi import codebook_reconstruct
from src.channels.deepmimo_csi import load_or_generate_deepmimo_heldout
from src.channels.sionna_csi import load_csi_split
from src.faults.injectors import LatentBitErrorFault, VersionMismatchFault
from src.metrics.csi_metrics import compute_nmse, compute_sgcs
from src.models.two_sided import TwoSidedCSIAutoencoder


plt.rcParams.update(
    {
        "font.family": "DejaVu Sans",
        "font.size": 10,
        "axes.titlesize": 11,
        "axes.titleweight": "bold",
        "axes.grid": True,
        "grid.alpha": 0.3,
        "grid.linestyle": "--",
        "figure.facecolor": "white",
        "axes.facecolor": "white",
    }
)


def _draw_box(ax, x, y, w, h, text, fc="#E8F1FA", ec="#1F5A99", lw=1.6, fontsize=9, bold=True):
    box = FancyBboxPatch(
        (x, y),
        w,
        h,
        boxstyle="round,pad=0.02,rounding_size=0.02",
        facecolor=fc,
        edgecolor=ec,
        linewidth=lw,
    )
    ax.add_patch(box)
    ax.text(
        x + w / 2,
        y + h / 2,
        text,
        ha="center",
        va="center",
        fontsize=fontsize,
        fontweight="bold" if bold else "normal",
        color="#111111",
    )


def _draw_arrow(ax, x0, y0, x1, y1, color="#222222", lw=1.6, style="-|>", ls="-"):
    ax.annotate(
        "",
        xy=(x1, y1),
        xytext=(x0, y0),
        arrowprops=dict(arrowstyle=style, color=color, lw=lw, linestyle=ls),
    )


def plot_system_and_fault_diagram(out_dir: Path) -> None:
    fig, ax = plt.subplots(figsize=(14, 7.2), constrained_layout=True)
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.axis("off")

    # Title
    ax.text(
        0.5,
        0.96,
        "Two-Sided AI/ML CSI Compression Lifecycle & Phase 1 Fault Injection Map",
        ha="center",
        va="center",
        fontsize=14,
        fontweight="bold",
    )

    # Main AI/ML pipeline (middle row, y=0.52..0.68)
    _draw_box(ax, 0.03, 0.53, 0.14, 0.14, "Channel H\n(4x4 BS, 32 SC)\nUMi / UMa / DeepMIMO", fc="#E8F5E9", ec="#2E7D32")
    _draw_box(ax, 0.22, 0.53, 0.15, 0.14, "UE Encoder\n(Conv2D + MLP)\nUE-Side", fc="#E3F2FD", ec="#1565C0")
    _draw_box(ax, 0.42, 0.53, 0.13, 0.14, "Binary STE\nQuantizer\nB bits {0,1}", fc="#EDE7F6", ec="#4527A0")
    _draw_box(ax, 0.60, 0.53, 0.14, 0.14, "gNB Decoder\n(MLP + Deconv)\ngNB-Side", fc="#E3F2FD", ec="#1565C0")
    _draw_box(ax, 0.79, 0.53, 0.18, 0.14, "Reconstructed CSI H^\n& MRT Precoder w^\n(NMSE, SGCS, Rate)", fc="#FFF3E0", ec="#EF6C00")

    _draw_arrow(ax, 0.17, 0.60, 0.22, 0.60)
    _draw_arrow(ax, 0.37, 0.60, 0.42, 0.60)
    _draw_arrow(ax, 0.55, 0.60, 0.60, 0.60)
    _draw_arrow(ax, 0.74, 0.60, 0.79, 0.60)
    ax.text(0.575, 0.625, "Uplink\nPayload", ha="center", va="bottom", fontsize=8, color="#333333")

    # Fault Injection Points (top row, y=0.77..0.89)
    _draw_box(ax, 0.02, 0.77, 0.17, 0.12, "5. DistributionShiftFault\n(UMa, DeepMIMO, AWGN)\nCause: environment", fc="#FFEBEE", ec="#C62828", fontsize=8.5)
    _draw_box(ax, 0.24, 0.77, 0.17, 0.12, "2. CoarseQuantization\n(Drop trailing bits)\nCause: encoder", fc="#FFEBEE", ec="#C62828", fontsize=8.5)
    _draw_box(ax, 0.44, 0.77, 0.17, 0.12, "1. LatentBitErrorFault\n(Indep & Burst BER)\nCause: feedback_path", fc="#FFEBEE", ec="#C62828", fontsize=8.5)
    _draw_box(ax, 0.64, 0.77, 0.17, 0.12, "3. StaleReportFault\n(Delay k slots, 1 & 15 m/s)\nCause: feedback_path", fc="#FFEBEE", ec="#C62828", fontsize=8.5)
    _draw_box(ax, 0.83, 0.77, 0.15, 0.12, "4. VersionMismatch\n(v0 / v_seed / v_uma)\nCause: enc / dec", fc="#FFEBEE", ec="#C62828", fontsize=8.5)

    _draw_arrow(ax, 0.10, 0.77, 0.10, 0.67, color="#C62828", ls="--")
    _draw_arrow(ax, 0.325, 0.77, 0.46, 0.67, color="#C62828", ls="--")
    _draw_arrow(ax, 0.525, 0.77, 0.575, 0.605, color="#C62828", ls="--")
    _draw_arrow(ax, 0.725, 0.77, 0.59, 0.615, color="#C62828", ls="--")
    _draw_arrow(ax, 0.905, 0.77, 0.69, 0.67, color="#C62828", ls="--")

    # Legacy Fallback & Future Phase 2+ Monitor (bottom rows)
    _draw_box(
        ax,
        0.22,
        0.27,
        0.52,
        0.13,
        "Legacy Type-II 2D-DFT PMI Fallback Baseline (Exact B Bits)\nWideband Top-L Beams (4L..6L bits) + Subband Mag/Phase Coeffs",
        fc="#F1F8E9",
        ec="#558B2F",
        fontsize=9.5,
    )
    _draw_arrow(ax, 0.10, 0.53, 0.22, 0.34, color="#558B2F", ls="-.")
    _draw_arrow(ax, 0.74, 0.34, 0.86, 0.53, color="#558B2F", ls="-.")

    _draw_box(
        ax,
        0.22,
        0.06,
        0.52,
        0.12,
        "Phase 2-3 Target: gNB-Side Monitor, Root-Cause Attribution & Fallback Switch\nObservables: Payload bit entropy, temporal autocorrelation, H^ smoothness, BLER/ACK",
        fc="#ECEFF1",
        ec="#455A64",
        fontsize=9,
    )
    _draw_arrow(ax, 0.67, 0.53, 0.55, 0.18, color="#455A64", ls=":")
    _draw_arrow(ax, 0.48, 0.18, 0.48, 0.27, color="#455A64", ls=":")

    fig.savefig(out_dir / "diagram_system_and_faults.png", dpi=200)
    plt.close(fig)


def plot_phase0_rd_curves(out_dir: Path) -> None:
    df = pd.read_csv("experiments/results/phase0_summary.csv")
    fig, axes = plt.subplots(1, 3, figsize=(14.5, 4.4), constrained_layout=True)

    series = [
        ("two_sided_ai", "umi_test", "AI (UMi in-dist)", "-o", "#0072BD"),
        ("two_sided_ai", "uma_heldout", "AI (UMa held-out)", "-s", "#D95319"),
        ("legacy_codebook_pmi", "umi_test", "Legacy Type-II (UMi)", "--^", "#77AC30"),
        ("legacy_codebook_pmi", "uma_heldout", "Legacy Type-II (UMa)", "--d", "#7E2F8E"),
    ]
    panels = [
        ("nmse_db_mean", "nmse_db_std", "NMSE (dB) [lower is better]"),
        ("sgcs_mean", "sgcs_std", "SGCS [higher is better]"),
        ("rate_mean", "rate_std", "Achievable Rate (bps/Hz @ 10 dB)"),
    ]

    for ax, (mcol, scol, ylabel) in zip(axes, panels):
        for method, split, label, fmt, color in series:
            sub = df[(df["method"] == method) & (df["split"] == split)].sort_values("bit_budget")
            ax.errorbar(
                sub["bit_budget"],
                sub[mcol],
                yerr=sub[scol],
                fmt=fmt,
                color=color,
                capsize=3,
                linewidth=1.8,
                markersize=6,
                label=label,
            )
        ax.set_xscale("log", base=2)
        ax.set_xticks([16, 32, 64, 128])
        ax.get_xaxis().set_major_formatter(plt.ScalarFormatter())
        ax.set_xlabel("Feedback Bit Budget B (bits)")
        ax.set_ylabel(ylabel)
    axes[2].axhline(3.4197, color="black", linestyle=":", linewidth=1.4, label="Genie UMi (3.42)")
    axes[0].legend(fontsize=8, loc="lower left")
    axes[2].legend(fontsize=8, loc="lower right")
    fig.suptitle("Phase 0 Hardened Baseline: Two-Sided AI vs. Legacy Type-II (Mean ± Std, 3 Seeds)", fontweight="bold")
    fig.savefig(out_dir / "phase0_rate_distortion_curves.png", dpi=200)
    plt.close(fig)


def plot_convergence_curves(out_dir: Path) -> None:
    fig, axes = plt.subplots(2, 2, figsize=(11, 7.5), constrained_layout=True)
    budgets = [16, 32, 64, 128]
    for ax, b in zip(axes.flat, budgets):
        dfs = [pd.read_csv(f"experiments/results/raw/loss_curve_B{b}_seed{s}.csv") for s in [42, 43, 44]]
        merged = pd.concat(dfs, ignore_index=True)
        agg = merged.groupby("epoch", as_index=False).agg(
            tr_m=("train_nmse_db", "mean"),
            tr_s=("train_nmse_db", "std"),
            va_m=("val_nmse_db", "mean"),
            va_s=("val_nmse_db", "std"),
        )
        ax.plot(agg["epoch"], agg["tr_m"], color="#0072BD", lw=1.8, label="Train NMSE (dB)")
        ax.fill_between(agg["epoch"], agg["tr_m"] - agg["tr_s"], agg["tr_m"] + agg["tr_s"], color="#0072BD", alpha=0.2)
        ax.plot(agg["epoch"], agg["va_m"], color="#D95319", lw=1.8, linestyle="--", label="Val NMSE (dB)")
        ax.fill_between(agg["epoch"], agg["va_m"] - agg["va_s"], agg["va_m"] + agg["va_s"], color="#D95319", alpha=0.2)
        ax.set_title(f"B = {b} bits (Final Val: {agg['va_m'].iloc[-1]:.2f} dB)")
        ax.set_xlabel("Epoch")
        ax.set_ylabel("NMSE (dB)")
        ax.legend(fontsize=8)
    fig.suptitle("Training & Validation Convergence Curves (20k UMi Train, 3 Seeds Mean ± Std)", fontweight="bold")
    fig.savefig(out_dir / "phase0_convergence_curves.png", dpi=200)
    plt.close(fig)


def plot_csi_visual_comparison(out_dir: Path) -> None:
    umi_test = load_csi_split("data/umi_test.npz")
    dm_test = load_or_generate_deepmimo_heldout(num_samples=3000, seed=42)
    x_umi = umi_test[0:1]
    x_dm = dm_test[0:1]

    m0 = TwoSidedCSIAutoencoder(bit_budget=64, hidden_dim=256)
    m0.load_state_dict(torch.load("experiments/results/raw/two_sided_B64_seed42.pt", map_location="cpu", weights_only=True))
    m0.eval()

    ms = TwoSidedCSIAutoencoder(bit_budget=64, hidden_dim=256)
    ms.load_state_dict(torch.load("experiments/results/raw/two_sided_B64_seed43.pt", map_location="cpu", weights_only=True))
    ms.eval()

    with torch.no_grad():
        ai_clean, bits_clean, _ = m0(x_umi)
        leg_clean = codebook_reconstruct(x_umi, bit_budget=64)
        ber_bits = LatentBitErrorFault().apply(bits_clean, {"severity": 0.10, "mode": "independent", "seed": 42}).value
        ai_ber = m0.decode_bits(ber_bits)
        mm_model = VersionMismatchFault().apply((m0, ms), {"enc_version": "v0", "dec_version": "v_seed", "seed": 42}).value
        ai_mm, _, _ = mm_model(x_umi)
        ai_dm, _, _ = m0(x_dm)

    def _mag(t):
        return torch.sqrt(t[0, 0] ** 2 + t[0, 1] ** 2).numpy()

    panels = [
        (x_umi, x_umi, "Ground Truth UMi #0"),
        (x_umi, ai_clean, "AI Clean (B=64)"),
        (x_umi, leg_clean, "Legacy Type-II (B=64)"),
        (x_umi, ai_ber, "AI + Bit Error (BER=0.10)"),
        (x_umi, ai_mm, "AI + Version Mismatch"),
        (x_dm, ai_dm, "AI on DeepMIMO #0"),
    ]

    fig, axes = plt.subplots(2, 3, figsize=(13.5, 6.8), constrained_layout=True)
    for ax, (ref, est, title) in zip(axes.flat, panels):
        im = ax.imshow(_mag(est), aspect="auto", cmap="viridis", origin="lower")
        _, nmse_db = compute_nmse(ref, est)
        sgcs = compute_sgcs(ref, est)
        if title.startswith("Ground Truth"):
            ax.set_title(title)
        else:
            ax.set_title(f"{title}\nNMSE={nmse_db:.2f} dB | SGCS={sgcs:.3f}")
        ax.set_xlabel("Subcarrier Index (k)")
        ax.set_ylabel("gNB Antenna Index")
        fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)

    fig.suptitle("Visual CSI Channel Magnitude |H(n_t, k)| Under Clean & Faulted Conditions (B=64)", fontweight="bold")
    fig.savefig(out_dir / "phase1_csi_heatmap_comparison.png", dpi=200)
    plt.close(fig)


def plot_rate_vs_fault_panel(out_dir: Path) -> None:
    df = pd.read_csv("experiments/results/phase1_fault_campaign.csv")
    faults = [
        ("latent_bit_error_independent", "Independent BER", True, False),
        ("latent_bit_error_burst", "Burst BER (len=4)", True, False),
        ("coarse_quantization", "Dropped Bit Fraction", False, False),
        ("stale_report_ped_1mps", "Delay (slots @ 0.5 ms, 1 m/s)", False, False),
        ("stale_report_veh_15mps", "Delay (slots @ 0.5 ms, 15 m/s)", False, False),
        ("distribution_shift_awgn", "Input Pilot SNR (dB)", False, True),
    ]
    fig, axes = plt.subplots(2, 3, figsize=(14.5, 7.8), constrained_layout=True)
    colors = ["#0072BD", "#D95319", "#EDB120", "#7E2F8E"]

    for ax, (ft, xlabel, logx, revx) in zip(axes.flat, faults):
        sub = df[df["fault_type"] == ft].copy()
        sub["sev_num"] = pd.to_numeric(sub["severity"], errors="coerce")
        for b, col in zip([16, 32, 64, 128], colors):
            ai = sub[(sub["method"] == "two_sided_ai") & (sub["bit_budget"] == b)].groupby("sev_num", as_index=False)["rate_bps_hz"].mean().sort_values("sev_num")
            lg = sub[(sub["method"] == "legacy_codebook_pmi") & (sub["bit_budget"] == b)].groupby("sev_num", as_index=False)["rate_bps_hz"].mean().sort_values("sev_num")
            ax.plot(ai["sev_num"], ai["rate_bps_hz"], "-o", color=col, lw=1.8, markersize=5, label=f"AI B={b}")
            ax.plot(lg["sev_num"], lg["rate_bps_hz"], "--x", color=col, lw=1.3, alpha=0.75)
        ax.set_title(ft.replace("_", " "))
        ax.set_xlabel(xlabel)
        ax.set_ylabel("Achievable Rate (bps/Hz)")
        if logx:
            ax.set_xscale("symlog", linthresh=1e-3)
        if revx:
            ax.invert_xaxis()
    axes.flat[0].legend(fontsize=8, loc="lower left")
    fig.suptitle("Phase 1 Fault Campaign: Achievable Rate (bps/Hz @ 10 dB) vs. Severity (Solid=AI, Dashed=Legacy)", fontweight="bold")
    fig.savefig(out_dir / "phase1_rate_vs_fault_severity.png", dpi=200)
    plt.close(fig)


def plot_scenario_and_mismatch_summary(out_dir: Path) -> None:
    df = pd.read_csv("experiments/results/phase1_fault_campaign.csv")
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.5, 5.2), constrained_layout=True)

    # Left: Scenario shift grouped bars at B=64 and B=16
    sc_names = ["umi_clean", "uma", "deepmimo_asu_3p5"]
    sc_labels = ["Sionna UMi\n(In-Dist)", "Sionna UMa\n(Held-Out)", "DeepMIMO ASU\n(Cross-Sim)"]
    x = np.arange(len(sc_names))
    w = 0.2
    bars = [
        ("two_sided_ai", 64, "AI B=64", "#0072BD", -1.5 * w),
        ("legacy_codebook_pmi", 64, "Legacy B=64", "#77AC30", -0.5 * w),
        ("two_sided_ai", 16, "AI B=16", "#D95319", 0.5 * w),
        ("legacy_codebook_pmi", 16, "Legacy B=16", "#7E2F8E", 1.5 * w),
    ]
    for method, b, label, col, offset in bars:
        vals = [
            df[(df["method"] == method) & (df["bit_budget"] == b) & (df["severity"] == sc)]["nmse_db"].mean()
            for sc in sc_names
        ]
        ax1.bar(x + offset, vals, width=w, color=col, label=label)
    ax1.axhline(0, color="black", lw=0.8)
    ax1.set_xticks(x)
    ax1.set_xticklabels(sc_labels)
    ax1.set_ylabel("NMSE (dB) [lower is better]")
    ax1.set_title("Cross-Scenario & Cross-Simulator Distribution Shift")
    ax1.legend(fontsize=8)

    # Right: Version mismatch heatmap at B=64
    mm = df[(df["fault_type"] == "version_mismatch") & (df["bit_budget"] == 64)].copy()
    mm[["enc", "dec"]] = mm["severity"].str.split("->", expand=True)
    order = ["v0", "v_seed", "v_under", "v_uma"]
    piv = mm.pivot(index="enc", columns="dec", values="nmse_db").reindex(index=order, columns=order)
    im = ax2.imshow(piv.values, cmap="viridis_r")
    ax2.set_xticks(range(len(order)))
    ax2.set_xticklabels(order)
    ax2.set_yticks(range(len(order)))
    ax2.set_yticklabels(order)
    ax2.set_xlabel("Decoder Version")
    ax2.set_ylabel("Encoder Version")
    ax2.set_title("Version Mismatch NMSE (dB) at B=64")
    for i in range(len(order)):
        for j in range(len(order)):
            ax2.text(j, i, f"{piv.values[i, j]:.2f}", ha="center", va="center", color="white", fontweight="bold", fontsize=9)
    fig.colorbar(im, ax=ax2, label="NMSE (dB)")

    fig.savefig(out_dir / "phase1_scenario_and_mismatch_summary.png", dpi=200)
    plt.close(fig)


def plot_all_budget_mismatch_heatmaps(out_dir: Path) -> None:
    df = pd.read_csv("experiments/results/phase1_fault_campaign.csv")
    order = ["v0", "v_seed", "v_under", "v_uma"]
    fig, axes = plt.subplots(2, 2, figsize=(10.5, 8.8), constrained_layout=True)
    for ax, b in zip(axes.flat, [16, 32, 64, 128]):
        mm = df[(df["fault_type"] == "version_mismatch") & (df["bit_budget"] == b)].copy()
        mm[["enc", "dec"]] = mm["severity"].str.split("->", expand=True)
        piv = mm.pivot(index="enc", columns="dec", values="nmse_db").reindex(index=order, columns=order)
        im = ax.imshow(piv.values, cmap="viridis_r", vmin=-12, vmax=4)
        ax.set_xticks(range(len(order)))
        ax.set_xticklabels(order)
        ax.set_yticks(range(len(order)))
        ax.set_yticklabels(order)
        ax.set_xlabel("Decoder Version")
        ax.set_ylabel("Encoder Version")
        ax.set_title(f"B = {b} bits (NMSE dB)")
        for i in range(len(order)):
            for j in range(len(order)):
                ax.text(j, i, f"{piv.values[i, j]:.2f}", ha="center", va="center", color="white", fontweight="bold", fontsize=8.5)
    fig.colorbar(im, ax=axes.ravel().tolist(), shrink=0.8, label="NMSE (dB)")
    fig.suptitle("Encoder x Decoder Version Mismatch Matrices Across All Bit Budgets", fontweight="bold")
    fig.savefig(out_dir / "phase1_version_mismatch_all_budgets.png", dpi=200)
    plt.close(fig)


def main() -> None:
    out_dir = Path("experiments/results/plots")
    out_dir.mkdir(parents=True, exist_ok=True)
    plot_system_and_fault_diagram(out_dir)
    plot_phase0_rd_curves(out_dir)
    plot_convergence_curves(out_dir)
    plot_csi_visual_comparison(out_dir)
    plot_rate_vs_fault_panel(out_dir)
    plot_scenario_and_mismatch_summary(out_dir)
    plot_all_budget_mismatch_heatmaps(out_dir)
    print(f"Generated 7 visual/pictorial figures in {out_dir}")


if __name__ == "__main__":
    main()
