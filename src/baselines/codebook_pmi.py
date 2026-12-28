"""Legacy Type-II-style 2D-DFT multi-beam + quantized coefficient PMI codebook baseline.

Supports parameterized configurations (num_beams L, num_subbands M, mag_bits, phase_bits,
oversampling os_r x os_c) under an exact feedback bit budget:
    B = L * log2(16 * os_r * os_c) + M * L * (mag_bits + phase_bits).
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Tuple
import math
import torch

from src.metrics.csi_metrics import evaluate_all_metrics, to_complex


@dataclass(frozen=True)
class TypeIIConfig:
    num_beams: int
    num_subbands: int
    mag_bits: int
    phase_bits: int
    os_r: int = 1
    os_c: int = 1

    @property
    def beam_bits(self) -> int:
        return int(round(math.log2(16 * self.os_r * self.os_c)))

    @property
    def total_bits(self) -> int:
        return self.num_beams * self.beam_bits + self.num_subbands * self.num_beams * (
            self.mag_bits + self.phase_bits
        )


# Official best Type-II configuration per bit budget (selected by Task 0a sweep)
OFFICIAL_TYPEII_CONFIGS: Dict[int, TypeIIConfig] = {
    16: TypeIIConfig(num_beams=1, num_subbands=2, mag_bits=1, phase_bits=4, os_r=2, os_c=2),
    32: TypeIIConfig(num_beams=2, num_subbands=2, mag_bits=2, phase_bits=3, os_r=2, os_c=2),
    64: TypeIIConfig(num_beams=4, num_subbands=2, mag_bits=2, phase_bits=3, os_r=2, os_c=2),
    128: TypeIIConfig(num_beams=4, num_subbands=4, mag_bits=3, phase_bits=4, os_r=1, os_c=1),
}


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


def _quantize_complex_coeffs(coeffs: torch.Tensor, mag_bits: int, phase_bits: int) -> torch.Tensor:
    """Quantize complex coefficients (B, M, L) using mag_bits amplitude + phase_bits PSK."""
    if mag_bits == 0:
        q_mag = torch.ones_like(coeffs.real)
    else:
        mag = torch.abs(coeffs)
        max_mag = torch.amax(mag, dim=2, keepdim=True).clamp_min(1e-8)
        rel_mag = mag / max_mag  # in [0, 1]
        n_levels = 2 ** mag_bits
        # Uniform mid-riser levels in [0.12, 0.95] for 1-bit or [0, 1] for >=2 bits
        if mag_bits == 1:
            q_mag = torch.where(rel_mag >= 0.50, torch.full_like(rel_mag, 0.90), torch.full_like(rel_mag, 0.12))
        else:
            step = 1.0 / n_levels
            idx = torch.clamp(torch.floor(rel_mag * n_levels), max=n_levels - 1)
            q_mag = (idx + 0.5) * step

    if phase_bits == 0:
        q_angle = torch.zeros_like(coeffs.real)
    else:
        n_ph = 2 ** phase_bits
        step_ph = 2.0 * math.pi / n_ph
        angle = torch.angle(coeffs)  # [-pi, pi]
        q_idx = torch.round(angle / step_ph)
        q_angle = q_idx * step_ph

    return q_mag * torch.exp(1j * q_angle)


def codebook_reconstruct(
    x: torch.Tensor,
    bit_budget: int,
    n_rows: int = 4,
    n_cols: int = 4,
    cfg: TypeIIConfig | None = None,
) -> torch.Tensor:
    """Reconstruct (B, 2, N_t, N_sc) CSI via Type-II-style 2D-DFT beam + quantized coeff feedback."""
    if cfg is None:
        if bit_budget not in OFFICIAL_TYPEII_CONFIGS:
            raise ValueError(f"Unsupported bit_budget {bit_budget}; expected one of {list(OFFICIAL_TYPEII_CONFIGS)}")
        cfg = OFFICIAL_TYPEII_CONFIGS[bit_budget]
    elif cfg.total_bits != bit_budget:
        raise ValueError(f"Config uses {cfg.total_bits} bits != bit_budget {bit_budget}")

    hc = to_complex(x)  # (B, N_t, N_sc)
    bsz, n_t, n_sc = hc.shape
    if n_sc % cfg.num_subbands != 0:
        raise ValueError(f"num_subcarriers ({n_sc}) must be divisible by {cfg.num_subbands}")
    sb_size = n_sc // cfg.num_subbands

    codebook = build_2d_dft_codebook(n_rows=n_rows, n_cols=n_cols, os_r=cfg.os_r, os_c=cfg.os_c).to(hc.device)

    # Wideband beam selection via orthogonal/greedy projection power
    proj = torch.einsum("kn,bns->bks", codebook.conj(), hc)
    wb_power = torch.sum(torch.abs(proj) ** 2, dim=2)  # (B, K)
    _, top_idx = torch.topk(wb_power, k=cfg.num_beams, dim=1)  # (B, L)
    selected_beams = codebook[top_idx]  # (B, L, N_t)

    # Subband-averaged channel vectors: (B, M, N_t)
    hc_sb = hc.view(bsz, n_t, cfg.num_subbands, sb_size).mean(dim=3).permute(0, 2, 1)

    # Project onto selected beams (if oversampled, least-squares pseudoinverse; if os=1, orthonormal dot)
    if cfg.os_r == 1 and cfg.os_c == 1:
        coeffs = torch.einsum("bmn,bln->bml", hc_sb, selected_beams.conj())
    else:
        # selected_beams: (B, L, N_t) -> solve (B, N_t, L) coeffs = hc_sb^T
        B_mat = selected_beams.permute(0, 2, 1)  # (B, N_t, L)
        coeffs = torch.linalg.lstsq(B_mat, hc_sb.permute(0, 2, 1)).solution.permute(0, 2, 1)  # (B, M, L)

    q_coeffs = _quantize_complex_coeffs(coeffs, mag_bits=cfg.mag_bits, phase_bits=cfg.phase_bits)
    h_sb_hat = torch.einsum("bml,bln->bmn", q_coeffs, selected_beams)
    h_hat = h_sb_hat.permute(0, 2, 1).unsqueeze(3).expand(-1, -1, -1, sb_size).reshape(bsz, n_t, n_sc)

    norms = torch.linalg.norm(h_hat.reshape(bsz, -1), dim=1).clamp_min(1e-8)
    h_hat = h_hat / norms[:, None, None]
    return torch.stack([h_hat.real, h_hat.imag], dim=1).float()


def _int_to_bits(vals: torch.Tensor, n_bits: int) -> torch.Tensor:
    """Convert integer tensor (...) to binary float tensor (..., n_bits) MSB-first."""
    if n_bits == 0:
        return torch.empty((*vals.shape, 0), dtype=torch.float32, device=vals.device)
    shifts = torch.arange(n_bits - 1, -1, -1, device=vals.device, dtype=torch.long)
    return ((vals.long().unsqueeze(-1) >> shifts) & 1).float()


def _bits_to_int(bits: torch.Tensor, n_bits: int) -> torch.Tensor:
    """Convert binary float tensor (..., n_bits) MSB-first to integer tensor (...)."""
    if n_bits == 0:
        return torch.zeros(bits.shape[:-1], dtype=torch.long, device=bits.device)
    weights = (2 ** torch.arange(n_bits - 1, -1, -1, device=bits.device, dtype=torch.long))
    return torch.sum((bits >= 0.5).long() * weights, dim=-1)


def codebook_encode_bits(
    x: torch.Tensor,
    bit_budget: int,
    n_rows: int = 4,
    n_cols: int = 4,
    cfg: TypeIIConfig | None = None,
) -> torch.Tensor:
    """Encode (B, 2, N_t, N_sc) CSI into an exact B-bit binary payload (B, bit_budget)."""
    if cfg is None:
        cfg = OFFICIAL_TYPEII_CONFIGS[bit_budget]
    hc = to_complex(x)
    bsz, n_t, n_sc = hc.shape
    sb_size = n_sc // cfg.num_subbands
    codebook = build_2d_dft_codebook(n_rows=n_rows, n_cols=n_cols, os_r=cfg.os_r, os_c=cfg.os_c).to(hc.device)

    proj = torch.einsum("kn,bns->bks", codebook.conj(), hc)
    wb_power = torch.sum(torch.abs(proj) ** 2, dim=2)
    _, top_idx = torch.topk(wb_power, k=cfg.num_beams, dim=1)  # (B, L)
    selected_beams = codebook[top_idx]

    hc_sb = hc.view(bsz, n_t, cfg.num_subbands, sb_size).mean(dim=3).permute(0, 2, 1)
    if cfg.os_r == 1 and cfg.os_c == 1:
        coeffs = torch.einsum("bmn,bln->bml", hc_sb, selected_beams.conj())
    else:
        B_mat = selected_beams.permute(0, 2, 1)
        coeffs = torch.linalg.lstsq(B_mat, hc_sb.permute(0, 2, 1)).solution.permute(0, 2, 1)

    # Quantize to integer indices
    if cfg.mag_bits > 0:
        mag = torch.abs(coeffs)
        rel_mag = mag / torch.amax(mag, dim=2, keepdim=True).clamp_min(1e-8)
        n_mag = 2 ** cfg.mag_bits
        if cfg.mag_bits == 1:
            mag_idx = (rel_mag >= 0.50).long()
        else:
            mag_idx = torch.clamp(torch.floor(rel_mag * n_mag), max=n_mag - 1).long()
    else:
        mag_idx = torch.zeros(coeffs.shape, dtype=torch.long, device=hc.device)

    if cfg.phase_bits > 0:
        n_ph = 2 ** cfg.phase_bits
        step_ph = 2.0 * math.pi / n_ph
        ph_idx = torch.remainder(torch.round(torch.angle(coeffs) / step_ph).long(), n_ph)
    else:
        ph_idx = torch.zeros(coeffs.shape, dtype=torch.long, device=hc.device)

    b_beam = _int_to_bits(top_idx, cfg.beam_bits).reshape(bsz, -1)
    b_mag = _int_to_bits(mag_idx, cfg.mag_bits).reshape(bsz, -1)
    b_ph = _int_to_bits(ph_idx, cfg.phase_bits).reshape(bsz, -1)
    payload = torch.cat([b_beam, b_mag, b_ph], dim=1)
    assert payload.shape == (bsz, bit_budget)
    return payload


def codebook_decode_bits(
    bits: torch.Tensor,
    bit_budget: int,
    n_rows: int = 4,
    n_cols: int = 4,
    n_sc: int = 32,
    cfg: TypeIIConfig | None = None,
) -> torch.Tensor:
    """Decode B-bit Type-II payload (B, bit_budget) back to (B, 2, N_t, N_sc) CSI."""
    if cfg is None:
        cfg = OFFICIAL_TYPEII_CONFIGS[bit_budget]
    bsz = bits.shape[0]
    n_t = n_rows * n_cols
    sb_size = n_sc // cfg.num_subbands
    codebook = build_2d_dft_codebook(n_rows=n_rows, n_cols=n_cols, os_r=cfg.os_r, os_c=cfg.os_c).to(bits.device)

    n_beam_bits = cfg.num_beams * cfg.beam_bits
    n_mag_bits = cfg.num_subbands * cfg.num_beams * cfg.mag_bits
    b_beam = bits[:, :n_beam_bits].view(bsz, cfg.num_beams, cfg.beam_bits)
    b_mag = bits[:, n_beam_bits : n_beam_bits + n_mag_bits].view(bsz, cfg.num_subbands, cfg.num_beams, cfg.mag_bits)
    b_ph = bits[:, n_beam_bits + n_mag_bits :].view(bsz, cfg.num_subbands, cfg.num_beams, cfg.phase_bits)

    top_idx = torch.clamp(_bits_to_int(b_beam, cfg.beam_bits), 0, codebook.shape[0] - 1)
    selected_beams = codebook[top_idx]  # (B, L, N_t)

    if cfg.mag_bits == 0:
        q_mag = torch.ones((bsz, cfg.num_subbands, cfg.num_beams), device=bits.device)
    else:
        mag_idx = _bits_to_int(b_mag, cfg.mag_bits).float()
        if cfg.mag_bits == 1:
            q_mag = torch.where(mag_idx >= 0.5, torch.full_like(mag_idx, 0.90), torch.full_like(mag_idx, 0.12))
        else:
            q_mag = (mag_idx + 0.5) / (2 ** cfg.mag_bits)

    if cfg.phase_bits == 0:
        q_angle = torch.zeros((bsz, cfg.num_subbands, cfg.num_beams), device=bits.device)
    else:
        ph_idx = _bits_to_int(b_ph, cfg.phase_bits).float()
        q_angle = ph_idx * (2.0 * math.pi / (2 ** cfg.phase_bits))

    q_coeffs = q_mag * torch.exp(1j * q_angle)
    h_sb_hat = torch.einsum("bml,bln->bmn", q_coeffs, selected_beams)
    h_hat = h_sb_hat.permute(0, 2, 1).unsqueeze(3).expand(-1, -1, -1, sb_size).reshape(bsz, n_t, n_sc)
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
    cfg: TypeIIConfig | None = None,
) -> Tuple[Dict[str, float], Dict[str, float]]:
    """Evaluate legacy Type-II-style codebook baseline on UMi test and UMa held-out test sets."""
    t_hat = codebook_reconstruct(test_x, bit_budget=bit_budget, n_rows=n_rows, n_cols=n_cols, cfg=cfg)
    h_hat = codebook_reconstruct(heldout_x, bit_budget=bit_budget, n_rows=n_rows, n_cols=n_cols, cfg=cfg)
    return (
        evaluate_all_metrics(test_x, t_hat, snr_db=snr_db),
        evaluate_all_metrics(heldout_x, h_hat, snr_db=snr_db),
    )
