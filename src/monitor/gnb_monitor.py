"""Phase 2: gNB-side fault monitor using only gNB-observable signals (no ground-truth H_t)."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Tuple
import numpy as np
import torch

from src.metrics.csi_metrics import compute_sgcs


OBSERVABLE_NAMES: List[str] = [
    "bit_entropy_mean",
    "bit_entropy_min",
    "bit_prob_l2",
    "bit_flip_rate",
    "spatial_roughness",
    "freq_roughness",
    "temporal_autocorr",
    "peak_to_mean_ratio",
]


@dataclass
class MonitorReport:
    observables: Dict[str, float]
    z_scores: Dict[str, float]
    anomaly_score: float
    is_anomaly: bool


def extract_window_observables(
    bits_win: torch.Tensor,
    h_hat_win: torch.Tensor,
    ref_bit_probs: np.ndarray | None = None,
) -> Dict[str, float]:
    """Extract 8 gNB-side observable statistics from a window of W consecutive reports.

    Args:
        bits_win: (W, B) payload bits/values received at gNB.
        h_hat_win: (W, 2, N_t, N_sc) reconstructed CSI at gNB.
        ref_bit_probs: Optional (B,) clean reference marginal bit probabilities.
    """
    b_np = bits_win.detach().cpu().numpy().astype(np.float64)
    p = np.clip(b_np.mean(axis=0), 1e-6, 1.0 - 1e-6)  # (B,)
    ent = -(p * np.log2(p) + (1.0 - p) * np.log2(1.0 - p))
    bit_entropy_mean = float(np.mean(ent))
    bit_entropy_min = float(np.min(ent))

    if ref_bit_probs is not None:
        bit_prob_l2 = float(np.linalg.norm(p - ref_bit_probs) / np.sqrt(len(p)))
    else:
        bit_prob_l2 = 0.0

    if b_np.shape[0] > 1:
        bit_flip_rate = float(np.mean(np.abs(b_np[1:] - b_np[:-1])))
    else:
        bit_flip_rate = 0.0

    h_cpu = h_hat_win.detach().cpu()
    # Spatial roughness: mean squared diff across adjacent gNB antennas
    spatial_diff = h_cpu[:, :, 1:, :] - h_cpu[:, :, :-1, :]
    spatial_roughness = float(torch.mean(spatial_diff ** 2).item())

    # Frequency roughness: mean squared diff across adjacent subcarriers
    freq_diff = h_cpu[:, :, :, 1:] - h_cpu[:, :, :, :-1]
    freq_roughness = float(torch.mean(freq_diff ** 2).item())

    # Temporal autocorrelation between consecutive reconstructed CSI frames
    if h_cpu.shape[0] > 1:
        temporal_autocorr = compute_sgcs(h_cpu[:-1], h_cpu[1:])
    else:
        temporal_autocorr = 1.0

    # Peak-to-mean magnitude ratio in reconstructed CSI
    mag = torch.sqrt(h_cpu[:, 0] ** 2 + h_cpu[:, 1] ** 2)
    peak_to_mean_ratio = float(torch.mean(torch.amax(mag, dim=(1, 2)) / torch.mean(mag, dim=(1, 2)).clamp_min(1e-8)).item())

    return {
        "bit_entropy_mean": bit_entropy_mean,
        "bit_entropy_min": bit_entropy_min,
        "bit_prob_l2": bit_prob_l2,
        "bit_flip_rate": bit_flip_rate,
        "spatial_roughness": spatial_roughness,
        "freq_roughness": freq_roughness,
        "temporal_autocorr": temporal_autocorr,
        "peak_to_mean_ratio": peak_to_mean_ratio,
    }


class GNBMonitor:
    """Standardized z-score anomaly detector running exclusively on gNB-side observables."""

    def __init__(self, window_size: int = 16, threshold: float = 3.0) -> None:
        self.window_size = int(window_size)
        self.threshold = float(threshold)
        self.ref_bit_probs: np.ndarray | None = None
        self.feat_mean: np.ndarray | None = None
        self.feat_std: np.ndarray | None = None

    def fit(self, clean_bits: torch.Tensor, clean_h_hat: torch.Tensor) -> "GNBMonitor":
        """Fit clean reference statistics on validation windows (no test data)."""
        b_np = clean_bits.detach().cpu().numpy().astype(np.float64)
        self.ref_bit_probs = np.clip(b_np.mean(axis=0), 1e-6, 1.0 - 1e-6)

        feats = []
        w = self.window_size
        n = clean_bits.shape[0]
        for start in range(0, n - w + 1, w):
            obs = extract_window_observables(
                clean_bits[start : start + w],
                clean_h_hat[start : start + w],
                ref_bit_probs=self.ref_bit_probs,
            )
            feats.append([obs[k] for k in OBSERVABLE_NAMES])

        mat = np.asarray(feats, dtype=np.float64)
        self.feat_mean = mat.mean(axis=0)
        self.feat_std = np.maximum(mat.std(axis=0), 1e-4)
        return self

    def score_window(self, bits_win: torch.Tensor, h_hat_win: torch.Tensor) -> MonitorReport:
        """Compute standardized z-scores and RMS anomaly score for one window."""
        if self.feat_mean is None or self.feat_std is None:
            raise RuntimeError("GNBMonitor must be fit() before calling score_window().")

        obs = extract_window_observables(bits_win, h_hat_win, ref_bit_probs=self.ref_bit_probs)
        vec = np.asarray([obs[k] for k in OBSERVABLE_NAMES], dtype=np.float64)
        z_vec = (vec - self.feat_mean) / self.feat_std
        z_dict = {k: float(z_vec[i]) for i, k in enumerate(OBSERVABLE_NAMES)}
        # RMS z-score across observables
        anomaly_score = float(np.sqrt(np.mean(z_vec ** 2)))
        return MonitorReport(
            observables=obs,
            z_scores=z_dict,
            anomaly_score=anomaly_score,
            is_anomaly=anomaly_score > self.threshold,
        )

    def calibrate_threshold(
        self,
        clean_bits: torch.Tensor,
        clean_h_hat: torch.Tensor,
        target_fpr: float = 0.05,
    ) -> float:
        """Set threshold at the (1 - target_fpr) quantile of clean validation window scores."""
        w = self.window_size
        scores = []
        for start in range(0, clean_bits.shape[0] - w + 1, w):
            rep = self.score_window(clean_bits[start : start + w], clean_h_hat[start : start + w])
            scores.append(rep.anomaly_score)
        self.threshold = float(np.quantile(scores, 1.0 - target_fpr))
        return self.threshold
