"""Legacy Type-II-style 2D-DFT multi-beam + quantized coefficient PMI codebook baseline.

Exact bit allocation for N_t = 16 (4x4 UPA), N_sc = 32 subcarriers, M = 4 subbands (8 sc/subband):
- Each 2D-DFT beam index in the 16-beam orthonormal basis uses 4 bits.
- Wideband selects L strongest orthogonal beams (4 * L bits).
- Each of the M = 4 subbands quantizes the L complex combining coefficients using
  3 bits/coefficient (1-bit amplitude in {0.35, 1.0} + 2-bit QPSK phase in {0, pi/2, pi, 3pi/2}).
- Total feedback bits B = 4 * L + 4 * L * 3 = 16 * L:
  - B = 16  -> L = 1 beam  (4 + 12  = 16 bits)
  - B = 32  -> L = 2 beams (8 + 24  = 32 bits)
  - B = 64  -> L = 4 beams (16 + 48 = 64 bits)
  - B = 128 -> L = 8 beams (32 + 96 = 128 bits)
"""

from __future__ import annotations

from typing import Dict
import math
import torch

from src.metrics.csi_metrics import evaluate_all_metrics, to_complex


def build_2d_dft_codebook(n_rows: int = 4, n_cols: int = 4, os_r: int = 1, os_c: int = 1) -> torch.Tensor:
    """Build unit-norm 2D-DFT spatial codebook of shape (K, n_rows * n_cols)."""
    k_r = n_rows * os_r
    k_c = n_cols * os_c
    r_idx = torch.arange(n_rows, dtype=torch.float32)
    c_idx = torch.arange(n_cols, dtype=torch.float32)

    beams = []
    for m in range(k_r):
        v_r = torch.exp(1j * 2.0 * math.pi * m * r_idx / k_r) / math.sqrt(n_rows)
        for n in range(k_c):
            v_c = torch.exp(1j * 2.0 * math.pi * n * c_idx / k_c) / math.sqrt(n_cols)
            beams.append(torch.kron(v_r, v_c))
    return torch.stack(beams, dim=0)  # (K, N_t)


def _quantize_complex_coeffs(coeffs: torch.Tensor) -> torch.Tensor:
    """Quantize complex coefficients (B, M, L) using 1-bit amplitude + 2-bit QPSK phase (3 bits/coeff)."""
    # Normalize per-sample/subband magnitude relative to max coefficient in that subband
    mag = torch.abs(coeffs)  # (B, M, L)
    max_mag = torch.amax(mag, dim=2, keepdim=True).clamp_min(1e-8)
    rel_mag = mag / max_mag  # in [0, 1]

    # 1-bit amplitude codebook: threshold 0.50 -> {0.12, 0.90}
    q_mag = torch.where(rel_mag >= 0.50, torch.full_like(rel_mag, 0.90), torch.full_like(rel_mag, 0.12))

    # 2-bit QPSK phase codebook: nearest of {0, pi/2, pi, 3pi/2}
    angle = torch.angle(coeffs)  # [-pi, pi]
    q_idx = torch.round(angle / (math.pi / 2.0))
    q_angle = q_idx * (math.pi / 2.0)

    return q_mag * torch.exp(1j * q_angle)


def codebook_reconstruct(
    x: torch.Tensor,
    bit_budget: int,
    n_rows: int = 4,
    n_cols: int = 4,
) -> torch.Tensor:
    """Reconstruct (B, 2, N_t, N_sc) CSI via Type-II-style 2D-DFT beam + quantized coeff feedback."""
    if bit_budget % 16 != 0 or bit_budget < 16 or bit_budget > 256:
        raise ValueError(f"bit_budget must be a multiple of 16 in [16, 256], got {bit_budget}")

    hc = to_complex(x)  # (B, N_t, N_sc)
    bsz, n_t, n_sc = hc.shape
    num_beams = bit_budget // 16  # L in {1, 2, 4, 8}
    num_subbands = 4
    if n_sc % num_subbands != 0:
        raise ValueError(f"num_subcarriers ({n_sc}) must be divisible by {num_subbands}")
    sb_size = n_sc // num_subbands

    codebook = build_2d_dft_codebook(n_rows=n_rows, n_cols=n_cols, os_r=1, os_c=1).to(hc.device)  # (16, N_t)

    # Wideband beam power across all subcarriers: project H onto orthonormal DFT basis
    # proj: (B, 16, N_sc)
    proj = torch.einsum("kn,bns->bks", codebook.conj(), hc)
    wb_power = torch.sum(torch.abs(proj) ** 2, dim=2)  # (B, 16)
    _, top_idx = torch.topk(wb_power, k=num_beams, dim=1)  # (B, L)

    # Gather selected beams: (B, L, N_t)
    selected_beams = codebook[top_idx]

    # Subband-averaged channel vectors: (B, M, N_t)
    hc_sb = hc.view(bsz, n_t, num_subbands, sb_size).mean(dim=3).permute(0, 2, 1)  # (B, M, N_t)

    # Project subband channels onto selected L beams: (B, M, L)
    coeffs = torch.einsum("bmn,bln->bml", hc_sb, selected_beams.conj())
    q_coeffs = _quantize_complex_coeffs(coeffs)  # (B, M, L)

    # Reconstruct per-subband spatial vector: (B, M, N_t)
    h_sb_hat = torch.einsum("bml,bln->bmn", q_coeffs, selected_beams)
    # Expand across subcarriers in each subband -> (B, N_t, N_sc)
    h_hat = h_sb_hat.permute(0, 2, 1).unsqueeze(3).expand(-1, -1, -1, sb_size).reshape(bsz, n_t, n_sc)

    # Unit Frobenius norm per sample
    norms = torch.linalg.norm(h_hat.reshape(bsz, -1), dim=1).clamp_min(1e-8)
    h_hat = h_hat / norms[:, None, None]
    return torch.stack([h_hat.real, h_hat.imag], dim=1).float()


def evaluate_codebook_baseline(
    test_x: torch.Tensor,
    heldout_x: torch.Tensor,
    bit_budget: int,
    snr_db: float = 10.0,
    n_rows: int = 4,
    n_cols: int = 4,
) -> tuple[Dict[str, float], Dict[str, float]]:
    """Evaluate legacy Type-II-style codebook baseline on UMi test and UMa held-out test sets."""
    t_hat = codebook_reconstruct(test_x, bit_budget=bit_budget, n_rows=n_rows, n_cols=n_cols)
    h_hat = codebook_reconstruct(heldout_x, bit_budget=bit_budget, n_rows=n_rows, n_cols=n_cols)
    return (
        evaluate_all_metrics(test_x, t_hat, snr_db=snr_db),
        evaluate_all_metrics(heldout_x, h_hat, snr_db=snr_db),
    )
