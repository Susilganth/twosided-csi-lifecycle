"""CI-free Phase 0 smoke tests for environment, determinism, and shapes."""

import torch
from src.utils import resolve_device, set_seed


def test_resolve_device_normalizes_cuda():
    dev = resolve_device("cuda")
    if torch.cuda.is_available():
        assert dev == "cuda:0"
    else:
        assert dev == "cpu"
    assert resolve_device("cpu") == "cpu"


def test_seed_determinism_cpu():
    set_seed(42, deterministic=True)
    a = torch.randn(4, 16, 32)
    set_seed(42, deterministic=True)
    b = torch.randn(4, 16, 32)
    assert torch.equal(a, b)


def test_sionna_tr38901_import_and_sample():
    from sionna.phy.channel import tr38901, cir_to_ofdm_channel, subcarrier_frequencies, gen_single_sector_topology

    set_seed(7, deterministic=True)
    fc = 3.5e9
    ut = tr38901.PanelArray(1, 1, "single", "V", "omni", fc, device="cpu")
    bs = tr38901.PanelArray(4, 4, "single", "V", "38.901", fc, device="cpu")
    ch = tr38901.UMi(fc, "low", ut, bs, "downlink", device="cpu")
    topo = gen_single_sector_topology(4, 1, "umi", device="cpu")
    ch.set_topology(*topo)
    a, tau = ch(num_time_samples=1, sampling_frequency=1e6)
    freqs = subcarrier_frequencies(32, 30e3, device="cpu")
    h_freq = cir_to_ofdm_channel(freqs, a, tau, normalize=True)
    assert h_freq.shape == (4, 1, 1, 1, 16, 1, 32)
