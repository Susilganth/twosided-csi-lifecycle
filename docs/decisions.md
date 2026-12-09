# Architecture & Experimental Decisions (Phase 0 — Hardened)

## 1. Framework & Simulator Choices
- **PyTorch (`2.11.0+cu128`) + Sionna (`sionna-no-rt 2.2.1`):** Sionna 2.x uses PyTorch natively, allowing unified tensor/device handling without TensorFlow/Mitsuba overhead.
- **Primary Channel Source:** Sionna `sionna.phy.channel.tr38901.UMi` (3GPP TR 38.901 Urban Microcell, `3.5 GHz`, FR1).
- **Held-Out Distribution-Shift Scenario:** Sionna `sionna.phy.channel.tr38901.UMa` (3GPP TR 38.901 Urban Macrocell, `3.5 GHz`), never seen during training.
- **Cross-Simulator Held-Out Source (Phase 1+):** `DeepMIMO` (`4.0.5`) installed as an optional extra.

## 2. Antenna, Subcarrier & Normalization Choices
- **gNB (`bs_array`):** `4 x 4` single-polarized (`N_t = 16` antennas), `38.901` element pattern.
- **UE (`ut_array`):** `1 x 1` single-antenna (`N_r = 1`), `omni` pattern.
- **Subcarriers:** `N_sc = 32` subcarriers at `30 kHz` spacing (`960 kHz` total span).
- **Tensor Representation:** `(2, N_t, N_sc)` = `(2, 16, 32)` real/imag float32 (`1,024` floats/sample).
- **Normalization:** Per-sample whole-matrix unit Frobenius-norm normalization:
  $$\tilde{H} = \frac{H}{\|H\|_F + \epsilon}, \quad \|\tilde{H}\|_F = 1.$$

## 3. Exact Metric Definitions & SNR Scaling
For true normalized channel $\tilde{H} \in \mathbb{C}^{N_t \times N_{sc}}$ and reconstructed channel $\hat{H} \in \mathbb{C}^{N_t \times N_{sc}}$ (with $k \in \{1,\dots,N_{sc}\}$ indexing subcarriers):
1. **Whole-Matrix NMSE:**
   $$\text{NMSE}_{\text{lin}} = \mathbb{E}\!\left[\frac{\|\tilde{H} - \hat{H}\|_F^2}{\|\tilde{H}\|_F^2}\right], \qquad \text{NMSE}_{\text{dB}} = 10\log_{10}(\text{NMSE}_{\text{lin}}).$$
2. **Per-Subcarrier SGCS (Subcarrier-Averaged Generalized Cosine Similarity):**
   $$\text{SGCS} = \mathbb{E}_{n, k}\!\left[\frac{|\langle \tilde{h}_{n,k}, \hat{h}_{n,k}\rangle|}{\|\tilde{h}_{n,k}\|_2\,\|\hat{h}_{n,k}\|_2 + \epsilon}\right].$$
3. **Downstream MRT Achievable Rate Proxy (Nominal Per-Subcarrier SNR):**
   Because $\|\tilde{H}\|_F^2 = \sum_{k=1}^{N_{sc}} \|\tilde{h}_k\|_2^2 = 1$, the mean per-subcarrier channel power is $1 / N_{sc}$ (`-15.05 dB` for $N_{sc}=32$). Without rescaling, a nominal $\text{SNR} = 10\text{ dB}$ yields an effective per-subcarrier SNR of $10 - 15.05 = -5.05\text{ dB}$ (genie rate $\approx \log_2(1 + 10/32) \approx 0.39\text{ bps/Hz}$).
   To ensure nominal `snr_db` equals the actual mean per-subcarrier SNR, we scale per-subcarrier channel power by $N_{sc}$ (restoring $\mathbb{E}_k[N_{sc}\|\tilde{h}_k\|_2^2] = 1$) inside `compute_achievable_rate`:
   $$R = \mathbb{E}_{n,k}\!\left[\log_2\!\left(1 + \text{SNR}_{\text{lin}}\cdot N_{sc}\,|\tilde{h}_{n,k}^H \hat{w}_{n,k}|^2\right)\right], \quad \hat{w}_{n,k} = \frac{\hat{h}_{n,k}}{\|\hat{h}_{n,k}\|_2 + \epsilon},$$
   with genie upper bound $R_{\text{genie}} = \mathbb{E}_{n,k}[\log_2(1 + \text{SNR}_{\text{lin}} \cdot N_{sc}\|\tilde{h}_{n,k}\|_2^2)]$.

## 4. Legacy Type-II-Style Codebook Bit Allocation
For $N_t = 16$ (`4x4` UPA), $N_{sc} = 32$ subcarriers, and $M = 4$ subbands (`8` subcarriers/subband):
- Orthonormal 2D-DFT spatial basis has `16` beams (`4` bits/beam index).
- Wideband selects $L$ strongest beams (`4L` bits).
- Each of the $M = 4$ subbands quantizes the $L$ complex combining coefficients using `3` bits/coefficient (`1`-bit relative magnitude `{0.12, 0.90}` + `2`-bit QPSK phase `{0, pi/2, pi, 3pi/2}`).
- Total bits $B = 4L + 4L \times 3 = 16L$:
  - $B = 16 \rightarrow L = 1$ (`4 + 12 = 16` bits)
  - $B = 32 \rightarrow L = 2$ (`8 + 24 = 32` bits)
  - $B = 64 \rightarrow L = 4$ (`16 + 48 = 64` bits)
  - $B = 128 \rightarrow L = 8$ (`32 + 96 = 128` bits)

## 5. Drop-Based Dataset Splits, Multi-Seed Training & Determinism
- **Drop-Based Splits:** Every channel drop is assigned a unique integer `drop_id` and generated with a drop-specific seed (`base_seed + drop_id` per generation batch). Disjoint `drop_id` ranges are assigned to `umi_train` (`20,000` drops, `drop_id` `0..19999`), `umi_val` (`3,000` drops, `20000..22999`), `umi_test` (`3,000` drops, `23000..25999`), and `uma_heldout_test` (`3,000` drops, `0..2999` on UMa). `drop_ids` are stored in each `.npz` and verified disjoint by `tests/test_splits.py`.
- **Multi-Seed Training:** Every bit budget is trained over `3` seeds (`[42, 43, 44]`) for `40` epochs (`batch_size=64`), reporting mean and standard deviation plus saved train/val loss curves.
- **Time-Evolving CSI Sequences:** `generate_csi_sequences()` generates `(N_drops, T_slots, 2, 16, 32)` sequences at configurable UE speeds (e.g., `1.0 m/s` pedestrian, `15.0 m/s` vehicular) and slot spacing (`0.5 ms`) for Phase 1+ staleness/monitoring experiments.
- **Determinism:** `src/utils.py` sets `PYTHONHASHSEED`, `random`, `numpy`, `torch`, and `sionna.phy.config.seed`, plus `torch.use_deterministic_algorithms(True, warn_only=True)` and `CUBLAS_WORKSPACE_CONFIG=:4096:8`. Sionna `2.2.1` requires `'cuda:0'` rather than `'cuda'`.
