# Phase 0 Hardened Baseline Summary

## Run Metadata
- **OS / Python:** Windows-11-10.0.26300-SP0 / Python 3.13.14
- **PyTorch:** `2.11.0+cu128` | **Sionna:** `2.2.1`
- **Device Used:** `cuda:0` (GPU: `NVIDIA GeForce RTX 2050`)
- **Dataset Sizes:** train=`20000`, val=`3000`, test=`3000`, heldout=`3000`
- **Training Seeds:** `[42, 43, 44]` (`epochs=35`, `batch_size=256`)
- **Nominal Per-Subcarrier SNR:** `10.0 dB`
- **Data Load/Gen Time:** `2.06s` | **Total Pipeline Time:** `1507.38s`

## Results (Mean ± Std Across Seeds)

| method | split | bit_budget | n_seeds | nmse_db_mean | nmse_db_std | sgcs_mean | sgcs_std | rate_mean | rate_std | genie_rate | train_time_s_mean | device |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| two_sided_ai | umi_test | 16 | 3 | -4.749 | 0.023 | 0.8684 | 0.0017 | 3.045 | 0.0054 | 3.4197 | 151.13 | cuda:0 |
| two_sided_ai | uma_heldout | 16 | 3 | -3.908 | 0.01 | 0.8423 | 0.0005 | 2.9306 | 0.0011 | 3.3865 | 151.13 | cuda:0 |
| legacy_codebook_pmi | umi_test | 16 | 1 | -1.537 | 0.0 | 0.7352 | 0.0 | 2.6259 | 0.0 | 3.4197 | 0.0 | cuda:0 |
| legacy_codebook_pmi | uma_heldout | 16 | 1 | -1.524 | 0.0 | 0.7403 | 0.0 | 2.6154 | 0.0 | 3.3865 | 0.0 | cuda:0 |
| two_sided_ai | umi_test | 32 | 3 | -7.594 | 0.008 | 0.9277 | 0.0003 | 3.2227 | 0.0009 | 3.4197 | 166.03 | cuda:0 |
| two_sided_ai | uma_heldout | 32 | 3 | -5.962 | 0.035 | 0.8907 | 0.001 | 3.08 | 0.0028 | 3.3865 | 166.03 | cuda:0 |
| legacy_codebook_pmi | umi_test | 32 | 1 | -3.024 | 0.0 | 0.8236 | 0.0 | 2.9155 | 0.0 | 3.4197 | 0.0 | cuda:0 |
| legacy_codebook_pmi | uma_heldout | 32 | 1 | -2.795 | 0.0 | 0.816 | 0.0 | 2.8635 | 0.0 | 3.3865 | 0.0 | cuda:0 |
| two_sided_ai | umi_test | 64 | 3 | -9.647 | 0.03 | 0.9531 | 0.0004 | 3.2945 | 0.0011 | 3.4197 | 111.78 | cuda:0 |
| two_sided_ai | uma_heldout | 64 | 3 | -7.218 | 0.004 | 0.9123 | 0.0003 | 3.1433 | 0.0005 | 3.3865 | 111.78 | cuda:0 |
| legacy_codebook_pmi | umi_test | 64 | 1 | -3.975 | 0.0 | 0.87 | 0.0 | 3.0578 | 0.0 | 3.4197 | 0.0 | cuda:0 |
| legacy_codebook_pmi | uma_heldout | 64 | 1 | -3.596 | 0.0 | 0.859 | 0.0 | 2.9962 | 0.0 | 3.3865 | 0.0 | cuda:0 |
| two_sided_ai | umi_test | 128 | 3 | -11.306 | 0.039 | 0.9668 | 0.0004 | 3.332 | 0.0011 | 3.4197 | 69.63 | cuda:0 |
| two_sided_ai | uma_heldout | 128 | 3 | -8.185 | 0.117 | 0.9269 | 0.0024 | 3.186 | 0.0079 | 3.3865 | 69.63 | cuda:0 |
| legacy_codebook_pmi | umi_test | 128 | 1 | -4.488 | 0.0 | 0.8893 | 0.0 | 3.1149 | 0.0 | 3.4197 | 0.0 | cuda:0 |
| legacy_codebook_pmi | uma_heldout | 128 | 1 | -4.125 | 0.0 | 0.8826 | 0.0 | 3.066 | 0.0 | 3.3865 | 0.0 | cuda:0 |

## Convergence Summary (Two-Sided AI, Mean Across Seeds)

| bit_budget | epochs | best_epoch_mean | init_train_nmse_db | final_train_nmse_db | init_val_nmse_db | final_val_nmse_db | best_val_nmse_db |
| --- | --- | --- | --- | --- | --- | --- | --- |
| 16.0 | 35.0 | 33.333 | -2.671 | -5.076 | -3.874 | -4.707 | -4.728 |
| 32.0 | 35.0 | 31.333 | -3.399 | -8.549 | -4.992 | -7.572 | -7.587 |
| 64.0 | 35.0 | 34.333 | -3.929 | -11.056 | -5.954 | -9.532 | -9.54 |
| 128.0 | 35.0 | 33.667 | -4.072 | -12.883 | -6.477 | -11.163 | -11.168 |
