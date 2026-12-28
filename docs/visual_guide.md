# Visual & Pictorial Guide (Phase 0 & Phase 1)

This guide collects all pictorial architecture diagrams, channel visualizations, MATLAB-style publication curves, and the reproducible MATLAB script ([plot_all_results.m](file:///C:/projects/twosided-csi-lifecycle/experiments/matlab/plot_all_results.m)).

---

## 1. Two-Sided CSI Lifecycle & Fault Injection Architecture

![System and Fault Injection Diagram](../experiments/results/plots/diagram_system_and_faults.png)

```mermaid
flowchart LR
    H["Channel H (UMi / UMa / DeepMIMO)"] -->|"5. DistributionShiftFault (environment)"| Enc["UEEncoder (Conv2D + MLP)"]
    Enc --> Q["BinarySTEQuantizer (B bits)"]
    Q -->|"2. CoarseQuantizationFault (encoder)"| UL["Uplink Feedback Channel"]
    UL -->|"1. LatentBitErrorFault (feedback_path)"| Dec["GNBDecoder (MLP + Deconv)"]
    UL -->|"3. StaleReportFault (k slots)"| Dec
    Dec -->|"4. VersionMismatchFault (enc / dec)"| Hhat["Reconstructed CSI & MRT Precoder"]
    H -->|"Fallback Path"| Leg["Legacy Type-II 2D-DFT Codebook (Exact B bits)"]
    Leg --> Hhat
```

---

## 2. Phase 0 Baseline: Rate–Distortion & Convergence

![Phase 0 Rate-Distortion Curves](../experiments/results/plots/phase0_rate_distortion_curves.png)

![Phase 0 Convergence Curves](../experiments/results/plots/phase0_convergence_curves.png)

---

## 3. Visual CSI Channel Magnitude $|H(n_t, k)|$ (Clean vs. Faulted at $B=64$)

![CSI Channel Heatmap Comparison](../experiments/results/plots/phase1_csi_heatmap_comparison.png)

---

## 4. Phase 1 Fault Campaign: Achievable Rate & Crossovers

![Phase 1 Rate vs Fault Severity](../experiments/results/plots/phase1_rate_vs_fault_severity.png)

![Scenario Shift and Version Mismatch Summary](../experiments/results/plots/phase1_scenario_and_mismatch_summary.png)

---

## 5. Regenerating Figures in Python or MATLAB
- **Python (runs in `.venv`):**
  ```powershell
  .\.venv\Scripts\python.exe -m experiments.plot_visuals
  ```
- **MATLAB (MATLAB Online or desktop MATLAB R2024b+):**
  ```matlab
  run('experiments/matlab/plot_all_results.m')
  ```
