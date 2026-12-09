# Project Risks & Mitigations (Phase 0)

| Risk | Impact | Mitigation |
| :--- | :--- | :--- |
| **4 GB VRAM limit (RTX 2050)** | OOM if batch size or model width grows in Phase 1+ | Keep Phase 0 batch size at `64`, compact tensor `(2, 16, 32)`, and `device` configurable (`cpu`/`cuda:0`). |
| **CPU vs. GPU floating-point drift** | Slight metric differences between local CPU, RTX 2050, and Colab | Use `deterministic: true` flags, log exact device/versions per run, and verify smoke-test parity within tolerance. |
| **Overfitting to UMi** | Poor generalization to UMa or DeepMIMO in Phase 1 | Hold out UMa (`1,000` samples) from Phase 0 onward and keep DeepMIMO ready for cross-simulator testing. |
| **Windows-specific warnings (`triton not found`)** | Noise in logs | Harmless PyTorch Windows warning; no Triton kernels are used. |
