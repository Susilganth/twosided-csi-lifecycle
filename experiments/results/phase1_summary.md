# Phase 1 Fault Campaign Summary

## Crossover Severities (AI Mean NMSE > Legacy Type-II NMSE)

| fault_type | bit_budget | crossover_vs_faulted_legacy | crossover_vs_clean_legacy |
| --- | --- | --- | --- |
| latent_bit_error_independent | 16 | Never in tested range | 0.05 |
| latent_bit_error_independent | 32 | Never in tested range | 0.1 |
| latent_bit_error_independent | 64 | Never in tested range | 0.1 |
| latent_bit_error_independent | 128 | Never in tested range | 0.2 |
| latent_bit_error_burst | 16 | Never in tested range | 0.05 |
| latent_bit_error_burst | 32 | Never in tested range | 0.1 |
| latent_bit_error_burst | 64 | Never in tested range | 0.1 |
| latent_bit_error_burst | 128 | Never in tested range | 0.1 |
| coarse_quantization | 16 | Never in tested range | 0.25 |
| coarse_quantization | 32 | Never in tested range | 0.5 |
| coarse_quantization | 64 | Never in tested range | 0.5 |
| coarse_quantization | 128 | Never in tested range | 0.5 |
| stale_report_ped_1mps | 16 | Never in tested range | Never in tested range |
| stale_report_ped_1mps | 32 | Never in tested range | Never in tested range |
| stale_report_ped_1mps | 64 | Never in tested range | Never in tested range |
| stale_report_ped_1mps | 128 | Never in tested range | Never in tested range |
| stale_report_veh_15mps | 16 | 5 | 2 |
| stale_report_veh_15mps | 32 | 5 | 2 |
| stale_report_veh_15mps | 64 | 5 | 1 |
| stale_report_veh_15mps | 128 | 5 | 1 |
| distribution_shift_awgn | 16 | Never in tested range | Never in tested range |
| distribution_shift_awgn | 32 | Never in tested range | Never in tested range |
| distribution_shift_awgn | 64 | Never in tested range | Never in tested range |
| distribution_shift_awgn | 128 | Never in tested range | Never in tested range |
| distribution_shift_scenario | 16 | deepmimo_asu_3p5 | deepmimo_asu_3p5 |
| distribution_shift_scenario | 32 | deepmimo_asu_3p5 | deepmimo_asu_3p5 |
| distribution_shift_scenario | 64 | deepmimo_asu_3p5 | deepmimo_asu_3p5 |
| distribution_shift_scenario | 128 | deepmimo_asu_3p5 | deepmimo_asu_3p5 |

## Version Mismatch Matrix at B=64 (NMSE dB)

| enc \ dec | v0 | v_seed | v_under | v_uma |
| --- | --- | --- | --- | --- |
| v0 | -9.690 | 3.228 | -8.672 | -1.910 |
| v_seed | 3.212 | -9.630 | 3.175 | 3.110 |
| v_under | -8.874 | 3.239 | -9.162 | -2.186 |
| v_uma | -2.496 | 3.122 | -2.571 | -8.385 |
