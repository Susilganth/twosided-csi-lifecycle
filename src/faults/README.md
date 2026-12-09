# Fault-Injector Design Note (Phase 1 Roadmap)

In Phase 0, `src/faults/base.py` provides empty interface stubs (`FaultInjector.apply(payload_or_model, config)`). No faults are injected in Phase 0.

## Planned Phase 1 Injection Points

| Fault Class | Injection Point | Target Object |
| :--- | :--- | :--- |
| **Latent bit errors** | Feedback channel between `UEEncoder`/`BinarySTEQuantizer` and `GNBDecoder` | `bits` tensor `{0, 1}^{B}` (random bit flips at BER $p$) |
| **Coarse quantization** | Inside `BinarySTEQuantizer` / UE quantizer output | Effective active bits or masked/zeroed bit positions |
| **Stale / delayed reports** | Feedback report buffer before `GNBDecoder.decode_bits` | Time-lagged `bits_{t - \Delta}` paired with current `H_t` |
| **Encoder–decoder version mismatch** | Model lifecycle / pairing registry | `UEEncoder` weights from version $v_A$ paired with `GNBDecoder` from $v_B$ |
| **Input distribution shift** | `src/channels/` data loader feeding `UEEncoder` | Held-out Sionna `UMa` (`data/uma_heldout_test.npz`) or `DeepMIMO` scenarios |
