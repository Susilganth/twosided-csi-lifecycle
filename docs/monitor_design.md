# gNB-Side Monitor Design Note (Pre-Phase 2)

> [!NOTE]
> **Scope:** Design note only. No monitor or detector is implemented in Phase 1.

At deployment, the gNB **does not** have access to the ground-truth channel $H_t$ or the UE's raw input. It only observes:
1. The received quantized payload `bits` $\in \{0, 1\}^B$ over time $t$.
2. The reconstructed CSI $\hat{H}_t = \text{Dec}(\text{bits}_t)$ and its internal decoder activations.
3. Auxiliary physical-layer telemetry (e.g., uplink ACK/NACK or CQI/MCS/BLER feedback from the UE).

## Candidate gNB-Side Observable Signals per Fault

| Fault | Candidate Observable Signals at gNB | Detectable at gNB? | Blind Spots / Limitations |
| :--- | :--- | :--- | :--- |
| **Latent Bit Errors** (`feedback_path`) | Sudden jump in bit-flip rate across consecutive slots; payload bit-balance / marginal entropy shift away from trained prior; high-frequency spatial/subcarrier roughness in $\hat{H}_t$ (loss of subcarrier smoothness). | **Yes (moderate–high BER)** | Very low BER (`1e-3`) may look like normal channel variation on a single slot; needs multi-slot windowing. |
| **Coarse Quantization** (`encoder`) | Zero variance / constant values in trailing bit positions (`bits[:, k:]`); sudden drop in payload entropy per bit; structured collapse of reconstructed rank/spatial diversity. | **Yes (strong)** | If the encoder scrambles/permutes bits before dropping, constant-bit detection is harder; requires entropy/mutual-info tracking. |
| **Stale / Delayed Reports** (`feedback_path`) | Unusually high temporal autocorrelation of `bits_t` with `bits_{t-1}` (repeated/frozen payloads) coupled with downstream CQI/BLER degradation despite high nominal predicted SGCS. | **Partially** | Without UE-side timestamp/sequence number or downlink BLER/ACK telemetry, a frozen channel (stationary UE) looks identical to a stale report. |
| **Version Mismatch** (`encoder`/`decoder`) | Persistent mismatch between decoder latent distribution prior and incoming bit marginal/pairwise statistics; abnormally high spatial-frequency irregularity in $\hat{H}_t$; persistent BLER spike immediately after a UE/gNB SW event. | **Yes** | Hard to distinguish `encoder` mismatch from `decoder` mismatch using only $\hat{H}_t$ without version metadata or handshake logs. |
| **Distribution Shift** (`environment`) | Gradual or sudden shift in decoder latent activation norms / bit-usage distribution; shift in reconstructed delay-spread / angular-spread statistics relative to UMi training baseline; increased AWGN-like floor in $\hat{H}_t$. | **Yes (scenario & heavy noise)** | Mild estimation noise (`20 dB` SNR) or subtle scenario shift may fall within normal UMi variance and require multi-sample statistical tests (e.g., MMD/KS on latent bits). |
