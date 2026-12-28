"""Generate reproducible Phase 1 plots, crossover table, and markdown summary."""

from __future__ import annotations

from pathlib import Path
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


def _find_crossover(
    df_fault: pd.DataFrame,
    bit_budget: int,
    higher_severity_is_worse: bool = True,
    clean_legacy_nmse: float | None = None,
) -> str:
    """Find first severity where AI mean NMSE (dB) exceeds legacy NMSE (dB) (AI worse than legacy)."""
    sub = df_fault[df_fault["bit_budget"] == bit_budget]
    ai = sub[sub["method"] == "two_sided_ai"].groupby("severity", as_index=False)["nmse_db"].mean()
    if clean_legacy_nmse is None:
        leg = sub[sub["method"] == "legacy_codebook_pmi"].groupby("severity", as_index=False)["nmse_db"].mean()
        merged = ai.merge(leg, on="severity", suffixes=("_ai", "_leg"))
    else:
        merged = ai.rename(columns={"nmse_db": "nmse_db_ai"})
        merged["nmse_db_leg"] = clean_legacy_nmse
    merged["sev_num"] = pd.to_numeric(merged["severity"], errors="coerce")
    merged = merged.sort_values("sev_num", ascending=higher_severity_is_worse)
    worse = merged[merged["nmse_db_ai"] > merged["nmse_db_leg"]]
    if len(worse) == 0:
        return "Never in tested range"
    return str(worse.iloc[0]["severity"])


def generate_plots_and_summary(
    csv_path: str | Path = "experiments/results/phase1_fault_campaign.csv",
    plots_dir: str | Path = "experiments/results/plots",
    summary_md: str | Path = "experiments/results/phase1_summary.md",
) -> None:
    df = pd.read_csv(csv_path)
    plots_dir = Path(plots_dir)
    plots_dir.mkdir(parents=True, exist_ok=True)

    # 1. Metric vs Severity plots for numeric-severity faults
    numeric_faults = [
        ("latent_bit_error_independent", "Independent Bit Error Rate (BER)", True, True),
        ("latent_bit_error_burst", "Burst Bit Error Rate (BER, len=4)", True, True),
        ("coarse_quantization", "Dropped Bit Fraction", False, True),
        ("stale_report_ped_1mps", "Feedback Delay (slots @ 0.5 ms, 1 m/s)", False, True),
        ("stale_report_veh_15mps", "Feedback Delay (slots @ 0.5 ms, 15 m/s)", False, True),
        ("distribution_shift_awgn", "Input Pilot SNR (dB)", False, False),
    ]

    clean_leg_map = (
        df[(df["method"] == "legacy_codebook_pmi") & (df["fault_type"] == "distribution_shift_umi_clean")]
        .groupby("bit_budget")["nmse_db"]
        .mean()
        .to_dict()
    )

    crossover_rows = []
    for ftype, xlabel, logx, higher_worse in numeric_faults:
        sub = df[df["fault_type"] == ftype].copy()
        sub["sev_num"] = pd.to_numeric(sub["severity"], errors="coerce")

        fig, axes = plt.subplots(1, 2, figsize=(12, 4.5), constrained_layout=True)
        for b, color in [(16, "C0"), (32, "C1"), (64, "C2"), (128, "C3")]:
            crossover_rows.append(
                {
                    "fault_type": ftype,
                    "bit_budget": b,
                    "crossover_vs_faulted_legacy": _find_crossover(sub, b, higher_severity_is_worse=higher_worse),
                    "crossover_vs_clean_legacy": _find_crossover(
                        sub, b, higher_severity_is_worse=higher_worse, clean_legacy_nmse=clean_leg_map[b]
                    ),
                }
            )
            ai = (
                sub[(sub["method"] == "two_sided_ai") & (sub["bit_budget"] == b)]
                .groupby("sev_num", as_index=False)
                .agg(nmse_mean=("nmse_db", "mean"), nmse_std=("nmse_db", "std"), sgcs_mean=("sgcs", "mean"))
                .sort_values("sev_num")
            )
            leg = (
                sub[(sub["method"] == "legacy_codebook_pmi") & (sub["bit_budget"] == b)]
                .groupby("sev_num", as_index=False)
                .agg(nmse_mean=("nmse_db", "mean"), sgcs_mean=("sgcs", "mean"))
                .sort_values("sev_num")
            )
            axes[0].plot(ai["sev_num"], ai["nmse_mean"], marker="o", color=color, label=f"AI B={b}")
            axes[0].plot(leg["sev_num"], leg["nmse_mean"], marker="x", linestyle="--", color=color, alpha=0.7, label=f"Legacy B={b}")
            axes[1].plot(ai["sev_num"], ai["sgcs_mean"], marker="o", color=color, label=f"AI B={b}")
            axes[1].plot(leg["sev_num"], leg["sgcs_mean"], marker="x", linestyle="--", color=color, alpha=0.7, label=f"Legacy B={b}")

        for ax, ylabel in [(axes[0], "NMSE (dB, lower is better)"), (axes[1], "SGCS (higher is better)")]:
            ax.set_xlabel(xlabel)
            ax.set_ylabel(ylabel)
            ax.grid(True, alpha=0.3)
            if logx:
                ax.set_xscale("symlog", linthresh=1e-3)
            if not higher_worse:
                ax.invert_xaxis()
        axes[1].legend(ncol=2, fontsize=8)
        fig.suptitle(f"Phase 1 Fault Sweep: {ftype}")
        fig.savefig(plots_dir / f"{ftype}.png", dpi=150)
        plt.close(fig)

    # 2. Scenario distribution shift bar chart
    sc_sub = df[df["fault_type"].str.startswith("distribution_shift_") & (df["fault_type"] != "distribution_shift_awgn")]
    fig, ax = plt.subplots(figsize=(8, 4.5), constrained_layout=True)
    for b, color in [(16, "C0"), (32, "C1"), (64, "C2"), (128, "C3")]:
        ai = sc_sub[(sc_sub["method"] == "two_sided_ai") & (sc_sub["bit_budget"] == b)].groupby("severity")["nmse_db"].mean()
        leg = sc_sub[(sc_sub["method"] == "legacy_codebook_pmi") & (sc_sub["bit_budget"] == b)].groupby("severity")["nmse_db"].mean()
        worse_sc = [sc for sc in ai.index if ai[sc] > leg[sc]]
        cross_sc = ", ".join(worse_sc) if worse_sc else "Never in tested range"
        crossover_rows.append(
            {
                "fault_type": "distribution_shift_scenario",
                "bit_budget": b,
                "crossover_vs_faulted_legacy": cross_sc,
                "crossover_vs_clean_legacy": cross_sc,
            }
        )
        xs = np.arange(len(ai))
        ax.plot(xs, ai.values, marker="o", color=color, label=f"AI B={b}")
        ax.plot(xs, leg.reindex(ai.index).values, marker="x", linestyle="--", color=color, alpha=0.7, label=f"Legacy B={b}")
    ax.set_xticks(range(len(ai.index)))
    ax.set_xticklabels(list(ai.index))
    ax.set_ylabel("NMSE (dB)")
    ax.set_title("Cross-Scenario & Cross-Simulator Distribution Shift")
    ax.grid(True, alpha=0.3)
    ax.legend(ncol=2, fontsize=8)
    fig.savefig(plots_dir / "distribution_shift_scenario.png", dpi=150)
    plt.close(fig)

    # 3. Version mismatch heatmap (B=64)
    mm = df[(df["fault_type"] == "version_mismatch") & (df["bit_budget"] == 64)].copy()
    mm[["enc", "dec"]] = mm["severity"].str.split("->", expand=True)
    piv = mm.pivot(index="enc", columns="dec", values="nmse_db")
    order = ["v0", "v_seed", "v_under", "v_uma"]
    piv = piv.reindex(index=order, columns=order)

    fig, ax = plt.subplots(figsize=(6, 5), constrained_layout=True)
    im = ax.imshow(piv.values, cmap="viridis_r")
    ax.set_xticks(range(len(order)))
    ax.set_xticklabels(order)
    ax.set_yticks(range(len(order)))
    ax.set_yticklabels(order)
    ax.set_xlabel("Decoder Version")
    ax.set_ylabel("Encoder Version")
    ax.set_title("Version Mismatch NMSE (dB) at B=64")
    for i in range(len(order)):
        for j in range(len(order)):
            ax.text(j, i, f"{piv.values[i, j]:.2f}", ha="center", va="center", color="white", fontsize=9)
    fig.colorbar(im, ax=ax, label="NMSE (dB)")
    fig.savefig(plots_dir / "version_mismatch_heatmap_B64.png", dpi=150)
    plt.close(fig)

    cross_df = pd.DataFrame(crossover_rows)
    cross_df.to_csv("experiments/results/phase1_crossovers.csv", index=False)

    # Write markdown summary
    lines = [
        "# Phase 1 Fault Campaign Summary",
        "",
        "## Crossover Severities (AI Mean NMSE > Legacy Type-II NMSE)",
        "",
        "| fault_type | bit_budget | crossover_vs_faulted_legacy | crossover_vs_clean_legacy |",
        "| --- | --- | --- | --- |",
    ]
    for _, r in cross_df.iterrows():
        lines.append(
            f"| {r['fault_type']} | {r['bit_budget']} | {r['crossover_vs_faulted_legacy']} | {r['crossover_vs_clean_legacy']} |"
        )
    lines.extend(["", "## Version Mismatch Matrix at B=64 (NMSE dB)", "", "| enc \\ dec | " + " | ".join(order) + " |", "| --- | " + " | ".join(["---"] * len(order)) + " |"])
    for i, enc in enumerate(order):
        lines.append("| " + enc + " | " + " | ".join(f"{piv.values[i, j]:.3f}" for j in range(len(order))) + " |")
    Path(summary_md).write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"Saved plots to {plots_dir} and summary to {summary_md}")


if __name__ == "__main__":
    generate_plots_and_summary()
