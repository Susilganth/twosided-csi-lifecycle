"""Legacy 2D-DFT Type-I-style PMI codebook CSI feedback baseline."""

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
            beam = torch.kron(v_r, v_c)  # (n_rows * n_cols,)
            beams.append(beam)
    return torch.stack(beams, dim=0)  # (K, N_t)


def codebook_reconstruct(
    x: torch.Tensor,
    bit_budget: int,
    n_rows: int = 4,
    n_cols: int = 4,
) -> torch.Tensor:
    """Reconstruct (B, 2, N_t, N_sc) CSI via subband 2D-DFT PMI selection within bit_budget."""
    hc = to_complex(x)  # (B, N_t, N_sc)
    bsz, n_t, n_sc = hc.shape

    # 16-beam 2D-DFT codebook -> 4 bits per subband PMI
    codebook = build_2d_dft_codebook(n_rows=n_rows, n_cols=n_cols, os_r=1, os_c=1).to(hc.device)
    bits_per_pmi = 4
    num_subbands = max(1, min(n_sc, bit_budget // bits_per_pmi))
    if n_sc % num_subbands != 0:
        raise ValueError(f"num_subcarriers ({n_sc}) must be divisible by num_subbands ({num_subbands})")
    sb_size = n_sc // num_subbands

    h_hat = torch.zeros_like(hc)
    for sb in range(num_subbands):
        s0 = sb * sb_size
        s1 = s0 + sb_size
        # Subband-averaged spatial vector (B, N_t)
        h_sb = torch.mean(hc[:, :, s0:s1], dim=2)
        # Inner product with each codebook beam: (B, K)
        proj = torch.matmul(h_sb.conj(), codebook.T)  # (B, K)
        best_idx = torch.argmax(torch.abs(proj), dim=1)  # (B,)
        chosen = codebook[best_idx]  # (B, N_t)
        # Optimal complex projection onto selected DFT beam for MMSE reconstruction
        alpha = torch.sum(chosen.conj() * h_sb, dim=1, keepdim=True)  # (B, 1)
        h_hat[:, :, s0:s1] = (chosen * alpha).unsqueeze(2).expand(-1, -1, sb_size)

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
    """Evaluate legacy 2D-DFT PMI baseline on UMi test and UMa held-out test sets."""
    t_hat = codebook_reconstruct(test_x, bit_budget=bit_budget, n_rows=n_rows, n_cols=n_cols)
    h_hat = codebook_reconstruct(heldout_x, bit_budget=bit_budget, n_rows=n_rows, n_cols=n_cols)
    return (
        evaluate_all_metrics(test_x, t_hat, snr_db=snr_db),
        evaluate_all_metrics(heldout_x, h_hat, snr_db=snr_db),
    )
