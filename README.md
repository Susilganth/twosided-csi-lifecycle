# twosided-csi-lifecycle

**Fault-Robust and Explainable Lifecycle Management for Two-Sided AI/ML CSI Compression**  
*Status:* **Phase 0 Complete** (environment, Sionna 3GPP 38.901 data pipeline, two-sided autoencoder baseline, legacy 2D-DFT PMI codebook baseline, and Phase 1 fault-injector stubs).

## Reproducing Phase 0 from a Clean Clone

1. **Create a local virtual environment and install dependencies (Python 3.13, Windows CUDA 12.8):**
   ```powershell
   git clone -b phase0-hardening https://github.com/Susilganth/twosided-csi-lifecycle.git
   cd twosided-csi-lifecycle
   python -m venv .venv
   .\.venv\Scripts\python.exe -m pip install --upgrade pip
   .\.venv\Scripts\python.exe -m pip install torch==2.11.0+cu128 torchvision==0.26.0+cu128 torchaudio==2.11.0+cu128 --index-url https://download.pytorch.org/whl/cu128
   .\.venv\Scripts\python.exe -m pip install -r requirements.txt
   # Optional for Phase 1+ cross-simulator tests:
   .\.venv\Scripts\python.exe -m pip install -r requirements-optional.txt
   ```
   *(On CPU-only machines or Google Colab, install standard PyTorch and `pip install -r requirements.txt`, or set `device: "cpu"` in `configs/phase0.yaml`.)*

2. **Run smoke & unit tests:**
   ```powershell
   .\.venv\Scripts\python.exe -m pytest -v
   ```

3. **Regenerate data, train all bit budgets (`16, 32, 64, 128`), and evaluate both baselines:**
   ```powershell
   .\.venv\Scripts\python.exe -m experiments.run_phase0 --config configs/phase0.yaml --regen-data
   ```
   *(Add `--device cpu` to force CPU execution.)*

4. **Run Phase 1 fault campaign, plots, and visual guide:**
   ```powershell
   .\.venv\Scripts\python.exe -m experiments.run_task0 --config configs/phase0.yaml
   .\.venv\Scripts\python.exe -m experiments.run_phase1_campaign --config configs/phase0.yaml
   .\.venv\Scripts\python.exe -m experiments.plot_phase1
   .\.venv\Scripts\python.exe -m experiments.plot_visuals
   ```

   Outputs are written to `experiments/results/` (`phase0_summary.csv`, `phase1_fault_campaign.csv`, `phase1_crossovers.csv`, `plots/`). See [docs/visual_guide.md](docs/visual_guide.md), [docs/fault_taxonomy.md](docs/fault_taxonomy.md), and [docs/monitor_design.md](docs/monitor_design.md).

## Repository Layout
- `configs/` — YAML experiment configs (`phase0.yaml`)
- `docs/` — `setup-notes.md`, `decisions.md`, `risks.md`, `literature.md` (empty template)
- `src/channels/` — Sionna 3GPP TR 38.901 (`UMi`, `UMa`) CSI generator
- `src/models/` — Two-sided UE encoder, STE bit quantizer, gNB decoder, and trainer
- `src/baselines/` — Legacy 2D-DFT PMI codebook baseline
- `src/metrics/` — NMSE (linear & dB), SGCS, and MRT achievable rate proxy
- `src/faults/` — Empty Phase 1 fault-injector interface stubs and design note
- `experiments/` — One-command runner (`run_phase0.py`) and saved summaries
- `notebooks/` — Colab-compatible notebook (`phase0_colab.ipynb`)
- `tests/` — CI-free `pytest` smoke and unit tests
