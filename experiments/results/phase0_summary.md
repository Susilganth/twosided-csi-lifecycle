# Phase 0 Baseline Summary

## Run Metadata
- **OS / Python:** Windows-11-10.0.26300-SP0 / Python 3.13.14
- **PyTorch:** `2.11.0+cu128` | **Sionna:** `2.2.1`
- **Device Used:** `cuda:0` (GPU: `NVIDIA GeForce RTX 2050`)
- **Seed:** `42` (`deterministic=True`)
- **Data Load/Gen Time:** `0.18s` | **Total Pipeline Time:** `85.67s`

## Results (NMSE, SGCS, Achievable Rate @ 10 dB SNR)

| method | split | bit_budget | nmse_linear | nmse_db | sgcs | rate_bps_hz | genie_rate_bps_hz | train_time_s | device | seed |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| two_sided_ai | umi_test | 16 | 0.361783 | -4.416 | 0.8504 | 0.3013 | 0.3898 | 21.56 | cuda:0 | 42 |
| two_sided_ai | uma_heldout | 16 | 0.425233 | -3.714 | 0.8229 | 0.287 | 0.388 | 21.56 | cuda:0 | 42 |
| legacy_codebook_pmi | umi_test | 16 | 0.525055 | -2.798 | 0.7442 | 0.2343 | 0.3898 | 0.0 | cuda:0 | 42 |
| legacy_codebook_pmi | uma_heldout | 16 | 0.535012 | -2.716 | 0.743 | 0.2349 | 0.388 | 0.0 | cuda:0 | 42 |
| two_sided_ai | umi_test | 32 | 0.203802 | -6.908 | 0.9151 | 0.3387 | 0.3898 | 20.91 | cuda:0 | 42 |
| two_sided_ai | uma_heldout | 32 | 0.273068 | -5.637 | 0.886 | 0.3223 | 0.388 | 20.91 | cuda:0 | 42 |
| legacy_codebook_pmi | umi_test | 32 | 0.505156 | -2.966 | 0.7471 | 0.2354 | 0.3898 | 0.0 | cuda:0 | 42 |
| legacy_codebook_pmi | uma_heldout | 32 | 0.506802 | -2.952 | 0.7461 | 0.2359 | 0.388 | 0.0 | cuda:0 | 42 |
| two_sided_ai | umi_test | 64 | 0.139041 | -8.569 | 0.9398 | 0.3534 | 0.3898 | 21.08 | cuda:0 | 42 |
| two_sided_ai | uma_heldout | 64 | 0.214009 | -6.696 | 0.9049 | 0.3335 | 0.388 | 21.08 | cuda:0 | 42 |
| legacy_codebook_pmi | umi_test | 64 | 0.499373 | -3.016 | 0.7477 | 0.2356 | 0.3898 | 0.0 | cuda:0 | 42 |
| legacy_codebook_pmi | uma_heldout | 64 | 0.496925 | -3.037 | 0.7471 | 0.2362 | 0.388 | 0.0 | cuda:0 | 42 |
| two_sided_ai | umi_test | 128 | 0.096957 | -10.134 | 0.9565 | 0.3636 | 0.3898 | 21.1 | cuda:0 | 42 |
| two_sided_ai | uma_heldout | 128 | 0.172629 | -7.629 | 0.9197 | 0.342 | 0.388 | 21.1 | cuda:0 | 42 |
| legacy_codebook_pmi | umi_test | 128 | 0.497792 | -3.03 | 0.7479 | 0.2356 | 0.3898 | 0.0 | cuda:0 | 42 |
| legacy_codebook_pmi | uma_heldout | 128 | 0.493834 | -3.064 | 0.7476 | 0.2363 | 0.388 | 0.0 | cuda:0 | 42 |
