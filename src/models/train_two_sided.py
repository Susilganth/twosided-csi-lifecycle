"""Training and evaluation loop for the two-sided CSI compression baseline."""

from __future__ import annotations

from pathlib import Path
from typing import Dict, List, Tuple
import math
import time

import pandas as pd
import torch

from src.metrics.csi_metrics import evaluate_all_metrics
from src.models.two_sided import TwoSidedCSIAutoencoder
from src.utils import set_seed


def train_and_evaluate_two_sided(
    train_x: torch.Tensor,
    val_x: torch.Tensor,
    test_x: torch.Tensor,
    heldout_x: torch.Tensor,
    bit_budget: int,
    seed: int,
    cfg: Dict,
    device: str,
) -> Tuple[Dict[str, float], Dict[str, float], float, Dict[str, float]]:
    """Train TwoSidedCSIAutoencoder for one (bit_budget, seed) and log loss curves."""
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

    train_x_dev = train_x.to(device)
    val_x_dev = val_x.to(device)
    n_train = train_x_dev.shape[0]

    best_val_nmse = float("inf")
    best_epoch = 0
    best_state = None
    curve_rows: List[Dict[str, float]] = []
    t0 = time.perf_counter()

    for ep in range(1, epochs + 1):
        model.train()
        perm = torch.randperm(n_train, device=device)
        ep_loss_sum = 0.0
        for start in range(0, n_train, batch_size):
            bx = train_x_dev[perm[start : start + batch_size]]
            optimizer.zero_grad(set_to_none=True)
            x_hat, _, _ = model(bx)
            per_sample_nmse = torch.sum((x_hat - bx) ** 2, dim=(1, 2, 3))
            loss = per_sample_nmse.mean()
            loss.backward()
            optimizer.step()
            ep_loss_sum += float(per_sample_nmse.sum().item())
        scheduler.step()

        train_nmse = ep_loss_sum / max(n_train, 1)

        model.eval()
        with torch.no_grad():
            v_hat, _, _ = model(val_x_dev)
            val_metrics = evaluate_all_metrics(val_x, v_hat.cpu(), snr_db=snr_db)
            val_nmse = val_metrics["nmse_linear"]
            if val_nmse < best_val_nmse:
                best_val_nmse = val_nmse
                best_epoch = ep
                best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}

        curve_rows.append(
            {
                "epoch": ep,
                "train_nmse": train_nmse,
                "train_nmse_db": 10.0 * math.log10(max(train_nmse, 1e-12)),
                "val_nmse": val_nmse,
                "val_nmse_db": val_metrics["nmse_db"],
            }
        )

    if device.startswith("cuda"):
        torch.cuda.synchronize()
    train_time_s = time.perf_counter() - t0

    raw_dir = Path(cfg["results"]["raw_dir"])
    raw_dir.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(curve_rows).to_csv(raw_dir / f"loss_curve_B{bit_budget}_seed{seed}.csv", index=False)

    if best_state is not None:
        model.load_state_dict(best_state)
    model.eval()
    torch.save(best_state, raw_dir / f"two_sided_B{bit_budget}_seed{seed}.pt")

    with torch.no_grad():
        tx_hat, _, _ = model(test_x.to(device))
        hx_hat, _, _ = model(heldout_x.to(device))
    test_metrics = evaluate_all_metrics(test_x.cpu(), tx_hat.cpu(), snr_db=snr_db)
    heldout_metrics = evaluate_all_metrics(heldout_x.cpu(), hx_hat.cpu(), snr_db=snr_db)

    conv_info = {
        "epochs": epochs,
        "best_epoch": best_epoch,
        "init_train_nmse_db": curve_rows[0]["train_nmse_db"],
        "final_train_nmse_db": curve_rows[-1]["train_nmse_db"],
        "init_val_nmse_db": curve_rows[0]["val_nmse_db"],
        "final_val_nmse_db": curve_rows[-1]["val_nmse_db"],
        "best_val_nmse_db": 10.0 * math.log10(max(best_val_nmse, 1e-12)),
    }
    return test_metrics, heldout_metrics, train_time_s, conv_info
