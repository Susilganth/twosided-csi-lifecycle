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

## Measured Phase 0 Hardened Runtimes (RTX 2050 `cuda:0`)
- **Full CSI dataset generation (`29,000` drop-disjoint samples: 20k train / 3k val / 3k test UMi + 3k held-out UMa):** `~15s`
- **Two-sided AI training (`35` epochs, `batch_size=256`, `lr=2e-3`):** `~70s–166s` per `(bit_budget, seed)` run
- **Full `experiments/run_phase0.py` (4 bit budgets × 3 seeds = 12 runs + Type-II codebook evaluations):** `1507.38s` (`~25m 07s`)
- **Unit test suite (`pytest -v`, 11 tests):** `3.65s`
