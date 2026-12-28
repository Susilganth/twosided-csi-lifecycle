# Phase 1 Fault Taxonomy

This document defines the five fault classes implemented in `src/faults/injectors.py`, where each fault is injected, which pipelines it applies to, and what real-world two-sided AI/ML CSI lifecycle failure it models.

---

## 1. `LatentBitErrorFault` (`true_cause = "feedback_path"`)
- **Injection Point:** Binary feedback payload `bits in {0, 1}^{N x B}` between the UE-side encoder/quantizer and the gNB-side decoder.
- **Pipelines Covered:** Both `two_sided_ai` (STE binary payload) and `legacy_codebook_pmi` (exact $B$-bit packed beam + magnitude + phase indices).
- **Variants & Severities:**
  - Independent bit-flip probability `ber in {0.0, 1e-3, 1e-2, 5e-2, 1e-1, 2e-1}`.
  - Contiguous burst-error variant (`burst_len = 4`) at the same target mean BERs.
- **Real Lifecycle Problem Modeled:** Uncorrected uplink physical/MAC-layer bit errors, HARQ residual errors, or noisy control-channel decoding corrupting the compressed CSI bitstring in transit.

## 2. `CoarseQuantizationFault` (`true_cause = "encoder"`)
- **Injection Point:** Quantizer/payload output at the UE encoder (`bits[:, n_keep:]` replaced by neutral symbol `0.5` for AI or `0.0` for legacy).
- **Pipelines Covered:** Both `two_sided_ai` and `legacy_codebook_pmi`.
- **Severities:** Fraction of payload bits dropped `drop_frac in {0.0, 0.25, 0.50, 0.75}`.
- **Real Lifecycle Problem Modeled:** UE-side firmware/power-saving downgrade, misconfigured bit-width truncation, or rate-matching mismatch where fewer effective bits are populated than the gNB decoder expects.

## 3. `StaleReportFault` (`true_cause = "feedback_path"`)
- **Injection Point:** Temporal feedback buffer pairing a delayed CSI report from slot `t - k` against the current target channel `H_t`.
- **Pipelines Covered:** Both `two_sided_ai` and `legacy_codebook_pmi` using `generate_csi_sequences()` (`0.5 ms` slot spacing) at pedestrian (`1.0 m/s`) and vehicular (`15.0 m/s`) UE speeds.
- **Severities:** Feedback delay `k in {0, 1, 2, 5, 10}` slots (`0.0 ms` to `5.0 ms`).
- **Real Lifecycle Problem Modeled:** PUCCH/PUSCH scheduling latency, feedback reporting periodicity, or backhaul/processing delay causing the gNB to beamform using outdated CSI in a time-varying channel.

## 4. `VersionMismatchFault` (`true_cause = "encoder"` or `"decoder"`)
- **Injection Point:** Model lifecycle pairing between `UEEncoder` (`enc_version`) and `GNBDecoder` (`dec_version`).
- **Pipelines Covered:** `two_sided_ai` only (the legacy Type-II codebook is standardized and stateless across versions, so version mismatch is an AI-specific lifecycle fault).
- **Variants:** Full `4 x 4` encoder × decoder matrix across `v0` (UMi, `seed=42`, `35` epochs), `v_seed` (UMi, `seed=43`, `35` epochs), `v_under` (UMi, `seed=42`, `10` epochs), and `v_uma` (UMa, `seed=42`, `35` epochs).
- **Real Lifecycle Problem Modeled:** Uncoordinated OTA model updates or multi-vendor interoperability drift where the UE and gNB run incompatible encoder/decoder checkpoints whose latent spaces are misaligned.

## 5. `DistributionShiftFault` (`true_cause = "environment"`)
- **Injection Point:** Input CSI tensor `H` entering the UE encoder (evaluated against clean target `H`).
- **Pipelines Covered:** Both `two_sided_ai` and `legacy_codebook_pmi`.
- **Sub-types:**
  - **(a) Scenario Shift (Sionna UMa):** Held-out 3GPP TR 38.901 Urban Macrocell (`data/uma_heldout_test.npz`).
  - **(b) Cross-Simulator Shift (DeepMIMO `asu_campus_3p5`):** Ray-traced `3.5 GHz` outdoor campus (`4x4` BS, `1` UE, `32` subcarriers at `30 kHz`, unit-Frobenius-normalized).
  - **(c) Input CSI Estimation Noise:** Complex AWGN on the UE's estimated channel at pilot SNRs `{inf, 20, 10, 5, 0} dB`.
- **Real Lifecycle Problem Modeled:** Deployment in an unseen cell/propagation environment (UMi -> UMa or ray-traced campus) or degraded UE channel estimation under low pilot SNR.
