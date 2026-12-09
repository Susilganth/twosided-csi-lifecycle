"""CSI reconstruction and downstream beamforming metrics."""

from __future__ import annotations

from typing import Dict, Tuple
import math
import torch


def to_complex(x: torch.Tensor) -> torch.Tensor:
    """Convert (B, 2, N_t, N_sc) real/imag tensor to (B, N_t, N_sc) complex tensor."""
    return torch.complex(x[:, 0], x[:, 1])


def compute_nmse(h_true: torch.Tensor, h_hat: torch.Tensor, eps: float = 1e-12) -> Tuple[float, float]:
    """Compute mean per-sample whole-matrix NMSE (linear and dB) for (B, 2, N_t, N_sc) tensors."""
    diff = (h_true - h_hat).reshape(h_true.shape[0], -1)
    ref = h_true.reshape(h_true.shape[0], -1)
    err_pow = torch.sum(diff ** 2, dim=1)
    ref_pow = torch.sum(ref ** 2, dim=1).clamp_min(eps)
    nmse_lin = float(torch.mean(err_pow / ref_pow).item())
    nmse_db = 10.0 * math.log10(max(nmse_lin, eps))
    return nmse_lin, nmse_db


def compute_sgcs(h_true: torch.Tensor, h_hat: torch.Tensor, eps: float = 1e-12) -> float:
    """Compute per-subcarrier generalized cosine similarity (SGCS), averaged over subcarriers and samples."""
    hc = to_complex(h_true)  # (B, N_t, N_sc)
    hh = to_complex(h_hat)
    inner = torch.abs(torch.sum(hc.conj() * hh, dim=1))  # (B, N_sc)
    denom = (torch.linalg.norm(hc, dim=1) * torch.linalg.norm(hh, dim=1)).clamp_min(eps)
    return float(torch.mean(inner / denom).item())


def compute_achievable_rate(
    h_true: torch.Tensor,
    h_hat: torch.Tensor,
    snr_db: float = 10.0,
    eps: float = 1e-12,
) -> Tuple[float, float]:
    """Compute MRT beamforming achievable rate (bits/s/Hz) at nominal per-subcarrier SNR.

    Because H_true is normalized to unit whole-matrix Frobenius norm (||H||_F = 1),
    the mean per-subcarrier channel power is 1 / N_sc. Multiplying by N_sc restores
    unit mean per-subcarrier channel power so `snr_db` equals the actual mean
    per-subcarrier SNR.
    """
    snr_lin = 10.0 ** (snr_db / 10.0)
    hc = to_complex(h_true)  # (B, N_t, N_sc)
    hh = to_complex(h_hat)
    n_sc = hc.shape[2]
    hh_norm = torch.linalg.norm(hh, dim=1, keepdim=True).clamp_min(eps)
    w_hat = hh / hh_norm  # unit-norm precoder per subcarrier
    eff_gain = n_sc * (torch.abs(torch.sum(hc.conj() * w_hat, dim=1)) ** 2)  # (B, N_sc)
    rate = torch.mean(torch.log2(1.0 + snr_lin * eff_gain)).item()

    opt_gain = n_sc * torch.sum(torch.abs(hc) ** 2, dim=1)  # (B, N_sc)
    genie_rate = torch.mean(torch.log2(1.0 + snr_lin * opt_gain)).item()
    return float(rate), float(genie_rate)


def evaluate_all_metrics(
    h_true: torch.Tensor,
    h_hat: torch.Tensor,
    snr_db: float = 10.0,
) -> Dict[str, float]:
    """Evaluate NMSE (linear & dB), SGCS, and achievable rate proxy."""
    nmse_lin, nmse_db = compute_nmse(h_true, h_hat)
    sgcs = compute_sgcs(h_true, h_hat)
    rate, genie_rate = compute_achievable_rate(h_true, h_hat, snr_db=snr_db)
    return {
        "nmse_linear": nmse_lin,
        "nmse_db": nmse_db,
        "sgcs": sgcs,
        "rate_bps_hz": rate,
        "genie_rate_bps_hz": genie_rate,
    }
