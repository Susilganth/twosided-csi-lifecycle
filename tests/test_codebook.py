"""Unit tests for legacy 2D-DFT PMI codebook baseline."""

import torch
from src.baselines.codebook_pmi import build_2d_dft_codebook, codebook_reconstruct


def test_2d_dft_codebook_orthonormality():
    cb = build_2d_dft_codebook(4, 4, 1, 1)
    assert cb.shape == (16, 16)
    gram = torch.matmul(cb, cb.conj().T)
    assert torch.allclose(gram.abs(), torch.eye(16), atol=1e-5)


def test_codebook_reconstruct_shapes_and_norm():
    x = torch.randn(4, 2, 16, 32)
    for b in [16, 32, 64, 128]:
        out = codebook_reconstruct(x, bit_budget=b)
        assert out.shape == (4, 2, 16, 32)
        norms = torch.linalg.norm(out.reshape(4, -1), dim=1)
        assert torch.allclose(norms, torch.ones(4), atol=1e-5)


def test_codebook_bit_encode_decode_roundtrip():
    from src.baselines.codebook_pmi import codebook_decode_bits, codebook_encode_bits

    x = torch.randn(4, 2, 16, 32)
    for b in [16, 32, 64, 128]:
        bits = codebook_encode_bits(x, bit_budget=b)
        assert bits.shape == (4, b)
        assert torch.all((bits == 0.0) | (bits == 1.0))
        dec = codebook_decode_bits(bits, bit_budget=b)
        ref = codebook_reconstruct(x, bit_budget=b)
        assert torch.allclose(dec, ref, atol=1e-4)
