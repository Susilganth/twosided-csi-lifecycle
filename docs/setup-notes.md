# Setup Notes (Phase 0)

## Machine & Environment
- **OS:** Windows 11 Home Single Language (10.0.26300), 64-bit
- **CPU:** 12th Gen Intel Core i5-12450H (8 cores, 12 logical processors), 15.71 GB RAM
- **GPU:** NVIDIA GeForce RTX 2050 (4096 MiB VRAM, Driver `621.14`)
- **Python:** `3.13.14`

## Key Package Versions (`.venv`)
- `torch==2.11.0+cu128` (`torchvision==0.26.0+cu128`, `torchaudio==2.11.0+cu128`)
- `sionna-no-rt==2.2.1`
- `DeepMIMO==4.0.5` (optional extra)
- `numpy==2.2.6`, `scipy==1.18.1`, `pandas==3.1.2`, `PyYAML==6.0.4`, `matplotlib==3.11.2`, `pytest==9.2.0`, `jupyter==1.1.1`

## Installation Commands (Local `.venv`)
```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install --upgrade pip
.\.venv\Scripts\python.exe -m pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu128
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe -m pip install -r requirements-optional.txt
```

## Early Smoke Test Results (Sionna + Tiny PyTorch Model)
- **CPU:** `h_freq=(16, 1, 1, 1, 16, 1, 32)`, channel gen `0.034s`, forward+backward `0.0028s`
- **GPU (`cuda:0`, RTX 2050):** `h_freq=(16, 1, 1, 1, 16, 1, 32)`, channel gen `1.480s` (includes CUDA warmup), forward+backward `0.0213s`

## Known Issues / Notes
- Sionna `2.2.1` rejects `"cuda"` and requires `"cuda:0"` (handled in `src/utils.py:resolve_device`).
- PyTorch on Windows emits `triton not found; flop counting will not work for triton kernels` — harmless, no Triton kernels are used.

## Measured Phase 0 Runtimes (RTX 2050 `cuda:0`)
- **Full CSI dataset generation (`9,000` samples: 6k train / 1k val / 1k test UMi + 1k held-out UMa):** `12.45s`
- **Two-sided AI training (`25` epochs, batch size `64`):** `~20.9s–21.6s` per bit budget (`16, 32, 64, 128`)
- **Full `experiments/run_phase0.py` (with cached `.npz` data, all 4 bit budgets + codebook evaluations):** `~1m 36s`
- **Unit test suite (`pytest -v`, 9 tests):** `3.63s`
