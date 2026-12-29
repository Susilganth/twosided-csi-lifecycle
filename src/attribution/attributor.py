"""Phase 3: Root-cause attribution and human-readable explanation for detected CSI faults."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Tuple
import numpy as np

from src.monitor.gnb_monitor import OBSERVABLE_NAMES


CAUSE_CLASSES: List[str] = ["healthy", "feedback_path", "encoder", "decoder", "environment"]

_PHYSICAL_HINTS: Dict[str, str] = {
    "bit_entropy_mean": "mean payload bit entropy shifted (quantizer collapse or bit bias)",
    "bit_entropy_min": "minimum per-bit entropy collapsed (trailing bits frozen/dropped)",
    "bit_prob_l2": "payload bit marginal distribution diverged from UMi reference",
    "bit_flip_rate": "temporal bit-flip rate abnormal (channel bit errors or frozen/stale payload)",
    "spatial_roughness": "reconstructed spatial array response is abnormally rough/unaligned",
    "freq_roughness": "reconstructed subcarrier profile lost frequency smoothness",
    "temporal_autocorr": "consecutive CSI frames abnormally static or decorrelated",
    "peak_to_mean_ratio": "reconstructed channel energy concentration shifted",
}


@dataclass
class DiagnosisReport:
    predicted_cause: str
    confidence: float
    anomaly_score: float
    class_probs: Dict[str, float]
    top_evidence: List[Tuple[str, float, str]]
    recommended_action: str
    explanation_text: str


class RootCauseAttributor:
    """Interpretable Gaussian-diagonal / softmax linear attributor over gNB observable z-scores."""

    def __init__(self, reg: float = 1.0) -> None:
        self.reg = float(reg)
        self.classes = CAUSE_CLASSES
        self.weights: np.ndarray | None = None  # (C, D)
        self.bias: np.ndarray | None = None  # (C,)

    def fit(self, z_features: np.ndarray, labels: List[str], lr: float = 0.1, steps: int = 400) -> "RootCauseAttributor":
        """Fit a regularized multinomial logistic classifier on validation observable z-scores."""
        x = np.asarray(z_features, dtype=np.float64)
        # Clip extreme z-scores so single-feature spikes don't destabilize logits
        x = np.clip(x, -25.0, 25.0)
        y_idx = np.array([self.classes.index(lbl) for lbl in labels], dtype=np.int64)
        n, d = x.shape
        c = len(self.classes)

        w = np.zeros((c, d), dtype=np.float64)
        b = np.zeros(c, dtype=np.float64)

        y_onehot = np.eye(c, dtype=np.float64)[y_idx]
        for _ in range(steps):
            logits = x @ w.T + b[None, :]
            logits -= np.max(logits, axis=1, keepdims=True)
            exp_l = np.exp(logits)
            probs = exp_l / np.sum(exp_l, axis=1, keepdims=True)
            diff = (probs - y_onehot) / n
            grad_w = diff.T @ x + (self.reg / n) * w
            grad_b = np.sum(diff, axis=0)
            w -= lr * grad_w
            b -= lr * grad_b

        self.weights = w
        self.bias = b
        return self

    def predict(self, z_scores: Dict[str, float], anomaly_score: float, is_anomaly: bool) -> DiagnosisReport:
        """Predict root cause and generate structured natural-language explanation."""
        if self.weights is None or self.bias is None:
            raise RuntimeError("RootCauseAttributor must be fit() before predict().")

        vec = np.clip(np.asarray([z_scores[k] for k in OBSERVABLE_NAMES], dtype=np.float64), -25.0, 25.0)
        logits = self.weights @ vec + self.bias
        logits -= np.max(logits)
        exp_l = np.exp(logits)
        probs = exp_l / np.sum(exp_l)
        prob_dict = {cls: float(probs[i]) for i, cls in enumerate(self.classes)}

        if not is_anomaly:
            pred_cause = "healthy"
            conf = float(prob_dict["healthy"])
            action = "KEEP_AI"
        else:
            # Exclude 'healthy' once monitor has flagged an anomaly
            fault_classes = [c for c in self.classes if c != "healthy"]
            pred_cause = max(fault_classes, key=lambda c: prob_dict[c])
            conf = float(prob_dict[pred_cause])
            action = "FALLBACK_TO_LEGACY"

        ranked = sorted(OBSERVABLE_NAMES, key=lambda k: abs(z_scores[k]), reverse=True)[:3]
        top_evidence = [(k, float(z_scores[k]), _PHYSICAL_HINTS[k]) for k in ranked]
        ev_str = "; ".join(f"{k} (z={zv:+.2f}: {hint})" for k, zv, hint in top_evidence)
        explanation = (
            f"Cause={pred_cause} (conf={conf:.2f}, anomaly_score={anomaly_score:.2f}). "
            f"Top gNB observables: {ev_str}. Action: {action}."
        )

        return DiagnosisReport(
            predicted_cause=pred_cause,
            confidence=conf,
            anomaly_score=anomaly_score,
            class_probs=prob_dict,
            top_evidence=top_evidence,
            recommended_action=action,
            explanation_text=explanation,
        )
