# Phases 2–4 Lifecycle Management Summary

## Phase 2: gNB-Side Monitor Detection (AUROC & TPR @ 5% Calibrated FPR)
Window size `W=16` reports, calibrated on `umi_val.npz` only (`target_fpr=0.05`).

 bit_budget              fault_scenario  threshold  auroc  tpr_at_cal_fpr  test_fpr
         64    bit_error_indep_ber=0.01      1.347 0.4984          0.0588    0.0802
         64    bit_error_indep_ber=0.05      1.347 0.4987          0.0588    0.0802
         64     bit_error_indep_ber=0.1      1.347 0.6020          0.1123    0.0802
         64     bit_error_indep_ber=0.2      1.347 0.8662          0.5080    0.0802
         64      coarse_quant_drop=0.25      1.347 0.9992          1.0000    0.0802
         64       coarse_quant_drop=0.5      1.347 1.0000          1.0000    0.0802
         64      coarse_quant_drop=0.75      1.347 1.0000          1.0000    0.0802
         64 version_mismatch_v_seed->v0      1.347 0.9993          1.0000    0.0802
         64  version_mismatch_v0->v_uma      1.347 0.9801          0.9305    0.0802
         64              dist_shift_uma      1.347 0.5781          0.0963    0.0802
         64         dist_shift_deepmimo      1.347 0.9977          1.0000    0.0802
         64         dist_shift_awgn_0dB      1.347 0.7396          0.3529    0.0802

## Phase 3: Root-Cause Attribution & Explainability (`B=64`)
- **Overall Held-Out Attribution Accuracy:** `55.61%`
- **Sample Explanations:**
  - **healthy:** Cause=healthy (conf=0.27, anomaly_score=0.64). Top gNB observables: temporal_autocorr (z=+1.31: consecutive CSI frames abnormally static or decorrelated); bit_flip_rate (z=+1.12: temporal bit-flip rate abnormal (channel bit errors or frozen/stale payload)); spatial_roughness (z=+0.43: reconstructed spatial array response is abnormally rough/unaligned). Action: KEEP_AI.
  - **feedback_path:** Cause=feedback_path (conf=0.39, anomaly_score=1.61). Top gNB observables: bit_entropy_min (z=-3.35: minimum per-bit entropy collapsed (trailing bits frozen/dropped)); bit_flip_rate (z=-1.92: temporal bit-flip rate abnormal (channel bit errors or frozen/stale payload)); bit_prob_l2 (z=+1.47: payload bit marginal distribution diverged from UMi reference). Action: FALLBACK_TO_LEGACY.
  - **encoder:** Cause=encoder (conf=0.85, anomaly_score=1.91). Top gNB observables: bit_flip_rate (z=-5.06: temporal bit-flip rate abnormal (channel bit errors or frozen/stale payload)); temporal_autocorr (z=+1.45: consecutive CSI frames abnormally static or decorrelated); bit_entropy_mean (z=+0.70: mean payload bit entropy shifted (quantizer collapse or bit bias)). Action: FALLBACK_TO_LEGACY.
  - **decoder:** Cause=decoder (conf=0.49, anomaly_score=1.38). Top gNB observables: peak_to_mean_ratio (z=+3.43: reconstructed channel energy concentration shifted); bit_entropy_mean (z=-1.18: mean payload bit entropy shifted (quantizer collapse or bit bias)); bit_prob_l2 (z=+1.07: payload bit marginal distribution diverged from UMi reference). Action: FALLBACK_TO_LEGACY.
  - **environment:** Cause=environment (conf=0.62, anomaly_score=3.46). Top gNB observables: bit_entropy_mean (z=-6.30: mean payload bit entropy shifted (quantizer collapse or bit bias)); bit_prob_l2 (z=+5.01: payload bit marginal distribution diverged from UMi reference); temporal_autocorr (z=+3.50: consecutive CSI frames abnormally static or decorrelated). Action: FALLBACK_TO_LEGACY.

## Phase 4: Closed-Loop Fallback Evaluation (`B=64`, 3 seeds, 1,280 slots across 8 regimes)

| policy | nmse_db_mean | nmse_db_std | sgcs_mean | rate_mean | rate_std | genie_rate | switches_mean |
| --- | --- | --- | --- | --- | --- | --- | --- |
| always_ai | -0.914 | 0.058 | 0.775 | 2.6882 | 0.0027 | 3.421 | 0.0 |
| always_legacy | -2.631 | 0.0 | 0.9087 | 3.1586 | 0.0 | 3.421 | 0.0 |
| monitor_fallback | -2.578 | 0.069 | 0.8976 | 3.1203 | 0.002 | 3.421 | 4.0 |
| oracle_fallback | -3.068 | 0.007 | 0.914 | 3.1703 | 0.0023 | 3.421 | 0.0 |
