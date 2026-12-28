"""Phase 1 fault injectors: bit errors, coarse quantization, staleness, version mismatch, distribution shift."""

from __future__ import annotations

from typing import Any, Dict, Tuple
import copy
import torch
import torch.nn as nn

from src.faults.base import FaultInjector, FaultOutput


def _make_generator(seed: int, device: torch.device) -> torch.Generator:
    g = torch.Generator(device=device)
    g.manual_seed(int(seed))
    return g


class LatentBitErrorFault(FaultInjector):
    """Flip quantized payload bits independently (BER p) or in contiguous bursts."""

    fault_type = "latent_bit_error"
    true_cause = "feedback_path"

    def apply(self, payload_or_model: torch.Tensor, config: Dict[str, Any]) -> FaultOutput:
        bits = payload_or_model.clone()
        ber = float(config.get("severity", config.get("ber", 0.0)))
        mode = str(config.get("mode", "independent"))  # "independent" | "burst"
        burst_len = int(config.get("burst_len", 4))
        seed = int(config.get("seed", 42))

        if ber <= 0.0:
            return FaultOutput(
                value=bits,
                metadata={
                    "fault_type": f"{self.fault_type}_{mode}",
                    "severity": ber,
                    "true_cause": self.true_cause,
                    "seed": seed,
                },
            )

        g = _make_generator(seed, bits.device)
        if mode == "independent":
            flips = (torch.rand(bits.shape, generator=g, device=bits.device) < ber).to(bits.dtype)
        elif mode == "burst":
            bsz, n_bits = bits.shape
            flips = torch.zeros_like(bits)
            # Expected burst starts per sample so mean bit-flip rate ~= ber
            p_start = min(1.0, ber / max(burst_len, 1))
            starts = torch.rand((bsz, n_bits), generator=g, device=bits.device) < p_start
            for offset in range(burst_len):
                shifted = torch.roll(starts, shifts=offset, dims=1)
                if offset > 0:
                    shifted[:, :offset] = False
                flips = torch.maximum(flips, shifted.to(bits.dtype))
        else:
            raise ValueError(f"Unsupported bit error mode: {mode}")

        faulted = torch.abs(bits - flips)  # XOR for {0, 1} floats
        return FaultOutput(
            value=faulted,
            metadata={
                "fault_type": f"{self.fault_type}_{mode}",
                "severity": ber,
                "true_cause": self.true_cause,
                "seed": seed,
                "actual_ber": float(flips.mean().item()),
            },
        )


class CoarseQuantizationFault(FaultInjector):
    """Simulate deployed quantizer with lower bit resolution (dropping a fraction of payload bits)."""

    fault_type = "coarse_quantization"
    true_cause = "encoder"

    def apply(self, payload_or_model: torch.Tensor, config: Dict[str, Any]) -> FaultOutput:
        bits = payload_or_model.clone()
        drop_frac = float(config.get("severity", 0.0))
        seed = int(config.get("seed", 42))
        n_bits = bits.shape[1]
        n_keep = max(1, int(round(n_bits * (1.0 - drop_frac)))) if drop_frac < 1.0 else 0

        if drop_frac > 0.0 and n_keep < n_bits:
            # Deterministic neutral fill (0.5 -> symbol 0.0 for AI, or 0 for legacy)
            fill_val = float(config.get("fill_val", 0.5))
            bits[:, n_keep:] = fill_val

        return FaultOutput(
            value=bits,
            metadata={
                "fault_type": self.fault_type,
                "severity": drop_frac,
                "true_cause": self.true_cause,
                "seed": seed,
                "active_bits": n_keep,
            },
        )


class StaleReportFault(FaultInjector):
    """Pair a delayed CSI report (k slots old) with the current target channel H_t."""

    fault_type = "stale_report"
    true_cause = "feedback_path"

    def apply(self, payload_or_model: torch.Tensor, config: Dict[str, Any]) -> FaultOutput:
        # payload_or_model: CSI sequence (N_drops, T_slots, 2, N_t, N_sc)
        seq = payload_or_model
        delay_slots = int(config.get("severity", config.get("delay_slots", 0)))
        seed = int(config.get("seed", 42))
        t_slots = seq.shape[1]
        if delay_slots < 0 or delay_slots >= t_slots:
            raise ValueError(f"delay_slots={delay_slots} out of range for T_slots={t_slots}")

        h_current = seq[:, -1]  # (N_drops, 2, N_t, N_sc)
        h_stale = seq[:, -1 - delay_slots]
        return FaultOutput(
            value=(h_stale, h_current),
            metadata={
                "fault_type": self.fault_type,
                "severity": delay_slots,
                "true_cause": self.true_cause,
                "seed": seed,
            },
        )


class VersionMismatchFault(FaultInjector):
    """Pair an encoder from one checkpoint with a decoder from another checkpoint."""

    fault_type = "version_mismatch"
    true_cause = "encoder"

    def apply(self, payload_or_model: Tuple[nn.Module, nn.Module], config: Dict[str, Any]) -> FaultOutput:
        enc_model, dec_model = payload_or_model
        enc_ver = str(config.get("enc_version", "v0"))
        dec_ver = str(config.get("dec_version", "v0"))
        cause = str(config.get("true_cause", "encoder"))
        seed = int(config.get("seed", 42))
        severity = 0.0 if enc_ver == dec_ver else 1.0

        # Build a non-mutating paired model shell
        paired = copy.deepcopy(dec_model)
        paired.encoder.load_state_dict(enc_model.encoder.state_dict())
        paired.eval()

        return FaultOutput(
            value=paired,
            metadata={
                "fault_type": self.fault_type,
                "severity": severity,
                "enc_version": enc_ver,
                "dec_version": dec_ver,
                "true_cause": cause,
                "seed": seed,
            },
        )


class DistributionShiftFault(FaultInjector):
    """Inject environment distribution shift: CSI estimation AWGN or held-out scenario."""

    fault_type = "distribution_shift"
    true_cause = "environment"

    def apply(self, payload_or_model: torch.Tensor, config: Dict[str, Any]) -> FaultOutput:
        x_clean = payload_or_model
        mode = str(config.get("mode", "awgn"))  # "awgn" | "scenario"
        seed = int(config.get("seed", 42))

        if mode == "scenario":
            scenario_name = str(config.get("scenario", "uma"))
            return FaultOutput(
                value=x_clean.clone(),
                metadata={
                    "fault_type": f"{self.fault_type}_{scenario_name}",
                    "severity": scenario_name,
                    "true_cause": self.true_cause,
                    "seed": seed,
                },
            )

        if mode == "awgn":
            snr_db = float(config.get("severity", float("inf")))
            if snr_db == float("inf"):
                return FaultOutput(
                    value=x_clean.clone(),
                    metadata={
                        "fault_type": f"{self.fault_type}_awgn",
                        "severity": snr_db,
                        "true_cause": self.true_cause,
                        "seed": seed,
                    },
                )
            g = _make_generator(seed, x_clean.device)
            # x_clean has ||x||_F = 1 over (2, N_t, N_sc) -> total variance per element = 1 / (2 * N_t * N_sc)
            n_elems = x_clean[0].numel()
            snr_lin = 10.0 ** (snr_db / 10.0)
            noise_std = (1.0 / (n_elems * snr_lin)) ** 0.5
            noise = torch.randn(x_clean.shape, generator=g, device=x_clean.device, dtype=x_clean.dtype) * noise_std
            x_noisy = x_clean + noise
            norms = torch.linalg.norm(x_noisy.reshape(x_noisy.shape[0], -1), dim=1).clamp_min(1e-8)
            x_noisy = x_noisy / norms[:, None, None, None]
            return FaultOutput(
                value=x_noisy,
                metadata={
                    "fault_type": f"{self.fault_type}_awgn",
                    "severity": snr_db,
                    "true_cause": self.true_cause,
                    "seed": seed,
                },
            )

        raise ValueError(f"Unsupported distribution shift mode: {mode}")
