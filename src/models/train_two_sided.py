"""Training and evaluation loop for the two-sided CSI compression baseline."""

from __future__ import annotations

from pathlib import Path
from typing import Dict, Tuple
import time

import torch
from torch.utils.data import DataLoader, TensorDataset

from src.metrics.csi_metrics import evaluate_all_metrics
from src.models.two_sided import TwoSidedCSIAutoencoder
from src.utils import set_seed


def train_and_evaluate_two_sided(
    train_x: torch.Tensor,
    val_x: torch.Tensor,
    test_x: torch.Tensor,
    heldout_x: torch.Tensor,
    bit_budget: int,
    cfg: Dict,
    device: str,
) -> Tuple[Dict[str, float], Dict[str, float], float]:
    """Train TwoSidedCSIAutoencoder for one bit budget and evaluate on UMi test & UMa held-out."""
    seed = int(cfg["seed"]) + int(bit_budget)
    set_seed(seed, deterministic=bool(cfg.get("deterministic", True)))

    tr_cfg = cfg["training"]
    m_cfg = cfg["model"]
    snr_db = float(cfg["metrics"]["snr_db"])
    batch_size = int(tr_cfg["batch_size"])
    epochs = int(tr_cfg["epochs"])

    model = TwoSidedCSIAutoencoder(
        bit_budget=bit_budget,
        hidden_dim=int(m_cfg["hidden_dim"]),
    ).to(device)
    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=float(tr_cfg["lr"]),
        weight_decay=float(tr_cfg["weight_decay"]),
    )
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs)

    train_loader = DataLoader(TensorDataset(train_x), batch_size=batch_size, shuffle=True)

    best_val_nmse = float("inf")
    best_state = None
    t0 = time.perf_counter()

    for _ in range(epochs):
        model.train()
        for (bx,) in train_loader:
            bx = bx.to(device)
            optimizer.zero_grad(set_to_none=True)
            x_hat, _, _ = model(bx)
            # Since ||bx||_F == 1, sum-squared error per sample equals per-sample NMSE
            loss = torch.sum((x_hat - bx) ** 2, dim=(1, 2, 3)).mean()
            loss.backward()
            optimizer.step()
        scheduler.step()

        model.eval()
        with torch.no_grad():
            vx = val_x.to(device)
            v_hat, _, _ = model(vx)
            val_metrics = evaluate_all_metrics(vx.cpu(), v_hat.cpu(), snr_db=snr_db)
            if val_metrics["nmse_linear"] < best_val_nmse:
                best_val_nmse = val_metrics["nmse_linear"]
                best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}

    if device.startswith("cuda"):
        torch.cuda.synchronize()
    train_time_s = time.perf_counter() - t0

    if best_state is not None:
        model.load_state_dict(best_state)
    model.eval()

    raw_dir = Path(cfg["results"]["raw_dir"])
    raw_dir.mkdir(parents=True, exist_ok=True)
    torch.save(best_state, raw_dir / f"two_sided_B{bit_budget}.pt")

    with torch.no_grad():
        tx_hat, _, _ = model(test_x.to(device))
        hx_hat, _, _ = model(heldout_x.to(device))
    test_metrics = evaluate_all_metrics(test_x.cpu(), tx_hat.cpu(), snr_db=snr_db)
    heldout_metrics = evaluate_all_metrics(heldout_x.cpu(), hx_hat.cpu(), snr_db=snr_db)
    return test_metrics, heldout_metrics, train_time_s
