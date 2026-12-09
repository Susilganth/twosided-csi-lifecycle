# Architecture & Experimental Decisions (Phase 0)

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
- **Normalization:** Per-sample unit Frobenius-norm normalization: $\tilde{H} = H / (\|H\|_F + \epsilon)$, so $\|\tilde{H}\|_F = 1$. This isolates spatial-frequency CSI structure from large-scale path loss, which is handled separately by power control.

## 3. Dataset Splits & Bit Budgets
- **Primary UMi:** `6,000` train / `1,000` validation / `1,000` test samples (generated with disjoint seed offsets).
- **Held-out UMa:** `1,000` test samples.
- **Batch size:** `64` (safe for 4 GB VRAM on RTX 2050 and fast on CPU).
- **Bit budgets:** $B \in \{16, 32, 64, 128\}$ bits per CSI report.

## 4. Seed Handling & GPU Nondeterminism
- `src/utils.py` sets `PYTHONHASHSEED`, `random`, `numpy.random`, `torch.manual_seed`, and `torch.cuda.manual_seed_all`.
- When `deterministic: true` in config, `torch.use_deterministic_algorithms(True, warn_only=True)`, `torch.backends.cudnn.deterministic = True`, `torch.backends.cudnn.benchmark = False`, and `CUBLAS_WORKSPACE_CONFIG=:4096:8` are enabled.
- Minor floating-point differences between CPU and CUDA kernels can still occur; all runs log exact `device`, `seed`, and package versions.
- Note: Sionna 2.2.1 requires `'cuda:0'` rather than `'cuda'` as its `device` argument; `resolve_device()` normalizes this automatically.
