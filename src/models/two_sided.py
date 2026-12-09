"""Two-sided AI/ML CSI compression model (UE encoder, STE bit quantizer, gNB decoder)."""

from __future__ import annotations

from typing import Tuple
import torch
import torch.nn as nn


class BinarySTEQuantizer(nn.Module):
    """Differentiable 1-bit-per-dimension STE quantizer mapping logits -> {0, 1} bits and {-1, +1} symbols."""

    def forward(self, logits: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        probs = torch.sigmoid(logits)
        bits = (probs >= 0.5).float()
        # Straight-through estimator: hard {-1, +1} in forward, smooth (2*probs - 1) gradient in backward
        soft_sym = 2.0 * probs - 1.0
        hard_sym = 2.0 * bits - 1.0
        z_q = soft_sym + (hard_sym - soft_sym).detach()
        return bits, z_q


class UEEncoder(nn.Module):
    """UE-side CSI encoder mapping (B, 2, 16, 32) -> bit_budget logits."""

    def __init__(self, bit_budget: int, hidden_dim: int = 256) -> None:
        super().__init__()
        self.conv = nn.Sequential(
            nn.Conv2d(2, 32, kernel_size=3, padding=1),
            nn.BatchNorm2d(32),
            nn.GELU(),
            nn.Conv2d(32, 64, kernel_size=3, stride=2, padding=1),
            nn.BatchNorm2d(64),
            nn.GELU(),
            nn.Conv2d(64, 64, kernel_size=3, stride=2, padding=1),
            nn.BatchNorm2d(64),
            nn.GELU(),
        )
        self.head = nn.Sequential(
            nn.Flatten(),
            nn.Linear(64 * 4 * 8, hidden_dim),
            nn.GELU(),
            nn.Linear(hidden_dim, bit_budget),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.head(self.conv(x))


class GNBDecoder(nn.Module):
    """gNB-side CSI decoder reconstructing unit-Frobenius-norm (B, 2, 16, 32) from quantized symbols."""

    def __init__(self, bit_budget: int, hidden_dim: int = 256) -> None:
        super().__init__()
        self.fc = nn.Sequential(
            nn.Linear(bit_budget, hidden_dim),
            nn.GELU(),
            nn.Linear(hidden_dim, 64 * 4 * 8),
            nn.GELU(),
        )
        self.deconv = nn.Sequential(
            nn.ConvTranspose2d(64, 64, kernel_size=4, stride=2, padding=1),
            nn.BatchNorm2d(64),
            nn.GELU(),
            nn.ConvTranspose2d(64, 32, kernel_size=4, stride=2, padding=1),
            nn.BatchNorm2d(32),
            nn.GELU(),
            nn.Conv2d(32, 2, kernel_size=3, padding=1),
        )

    def forward(self, z_q: torch.Tensor) -> torch.Tensor:
        h = self.fc(z_q).view(-1, 64, 4, 8)
        out = self.deconv(h)
        norms = torch.linalg.norm(out.reshape(out.shape[0], -1), dim=1).clamp_min(1e-8)
        return out / norms[:, None, None, None]


class TwoSidedCSIAutoencoder(nn.Module):
    """Two-sided CSI compression model: UE encoder -> bit quantizer -> gNB decoder."""

    def __init__(self, bit_budget: int, hidden_dim: int = 256) -> None:
        super().__init__()
        self.bit_budget = bit_budget
        self.encoder = UEEncoder(bit_budget=bit_budget, hidden_dim=hidden_dim)
        self.quantizer = BinarySTEQuantizer()
        self.decoder = GNBDecoder(bit_budget=bit_budget, hidden_dim=hidden_dim)

    def encode(self, x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        logits = self.encoder(x)
        bits, z_q = self.quantizer(logits)
        return bits, z_q

    def decode_bits(self, bits: torch.Tensor) -> torch.Tensor:
        z_q = 2.0 * bits - 1.0
        return self.decoder(z_q)

    def forward(self, x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        bits, z_q = self.encode(x)
        x_hat = self.decoder(z_q)
        return x_hat, bits, z_q
