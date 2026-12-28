"""Unit tests for all 5 Phase 1 fault injectors (determinism, shapes, metadata)."""

import torch
from src.faults.injectors import (
    CoarseQuantizationFault,
    DistributionShiftFault,
    LatentBitErrorFault,
    StaleReportFault,
    VersionMismatchFault,
)
from src.models.two_sided import TwoSidedCSIAutoencoder


def test_latent_bit_error_independent_and_burst_determinism():
    bits = torch.randint(0, 2, (8, 64)).float()
    inj = LatentBitErrorFault()
    out0 = inj.apply(bits, {"severity": 0.0, "mode": "independent", "seed": 42})
    assert torch.equal(out0.value, bits)
    assert out0.metadata["true_cause"] == "feedback_path"

    a = inj.apply(bits, {"severity": 0.1, "mode": "independent", "seed": 42})
    b = inj.apply(bits, {"severity": 0.1, "mode": "independent", "seed": 42})
    assert torch.equal(a.value, b.value)
    assert not torch.equal(a.value, bits)

    ba = inj.apply(bits, {"severity": 0.1, "mode": "burst", "burst_len": 4, "seed": 7})
    bb = inj.apply(bits, {"severity": 0.1, "mode": "burst", "burst_len": 4, "seed": 7})
    assert torch.equal(ba.value, bb.value)
    assert ba.metadata["fault_type"] == "latent_bit_error_burst"


def test_coarse_quantization_drops_trailing_bits():
    bits = torch.ones(4, 32)
    inj = CoarseQuantizationFault()
    out = inj.apply(bits, {"severity": 0.5, "fill_val": 0.5, "seed": 42})
    assert out.metadata["active_bits"] == 16
    assert torch.all(out.value[:, :16] == 1.0)
    assert torch.all(out.value[:, 16:] == 0.5)
    assert out.metadata["true_cause"] == "encoder"


def test_stale_report_pairs_lagged_and_current():
    seq = torch.randn(4, 6, 2, 16, 32)
    inj = StaleReportFault()
    out = inj.apply(seq, {"severity": 3, "seed": 42})
    h_stale, h_cur = out.value
    assert torch.equal(h_cur, seq[:, -1])
    assert torch.equal(h_stale, seq[:, -4])
    assert out.metadata["true_cause"] == "feedback_path"


def test_version_mismatch_pairs_encoder_and_decoder():
    m_enc = TwoSidedCSIAutoencoder(bit_budget=16, hidden_dim=64)
    m_dec = TwoSidedCSIAutoencoder(bit_budget=16, hidden_dim=64)
    inj = VersionMismatchFault()
    out = inj.apply((m_enc, m_dec), {"enc_version": "v1", "dec_version": "v0", "seed": 42})
    paired = out.value
    p_enc = next(paired.encoder.parameters())
    p_orig_enc = next(m_enc.encoder.parameters())
    p_dec = next(paired.decoder.parameters())
    p_orig_dec = next(m_dec.decoder.parameters())
    assert torch.equal(p_enc, p_orig_enc)
    assert torch.equal(p_dec, p_orig_dec)
    assert out.metadata["severity"] == 1.0


def test_distribution_shift_awgn_determinism_and_norm():
    x = torch.randn(4, 2, 16, 32)
    x = x / torch.linalg.norm(x.reshape(4, -1), dim=1)[:, None, None, None]
    inj = DistributionShiftFault()
    a = inj.apply(x, {"mode": "awgn", "severity": 5.0, "seed": 99})
    b = inj.apply(x, {"mode": "awgn", "severity": 5.0, "seed": 99})
    assert torch.equal(a.value, b.value)
    norms = torch.linalg.norm(a.value.reshape(4, -1), dim=1)
    assert torch.allclose(norms, torch.ones(4), atol=1e-5)
    assert a.metadata["true_cause"] == "environment"
