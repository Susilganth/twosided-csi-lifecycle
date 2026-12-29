"""Phase 4: Hysteresis-based fallback controller switching between Two-Sided AI and Legacy Type-II."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import List


@dataclass
class FallbackController:
    """Closed-loop hysteresis controller for AI <-> Legacy Type-II CSI feedback switching."""

    enter_threshold: float
    exit_threshold: float
    enter_patience: int = 2
    exit_patience: int = 3
    mode: str = "AI"  # "AI" | "LEGACY"
    _bad_streak: int = 0
    _good_streak: int = 0
    num_switches: int = 0
    mode_history: List[str] = field(default_factory=list)

    def step(self, anomaly_score: float) -> str:
        """Update controller state from current window anomaly_score and return active mode."""
        if self.mode == "AI":
            if anomaly_score > self.enter_threshold:
                self._bad_streak += 1
                if self._bad_streak >= self.enter_patience:
                    self.mode = "LEGACY"
                    self._bad_streak = 0
                    self._good_streak = 0
                    self.num_switches += 1
            else:
                self._bad_streak = 0
        else:  # LEGACY
            if anomaly_score < self.exit_threshold:
                self._good_streak += 1
                if self._good_streak >= self.exit_patience:
                    self.mode = "AI"
                    self._good_streak = 0
                    self._bad_streak = 0
                    self.num_switches += 1
            else:
                self._good_streak = 0

        self.mode_history.append(self.mode)
        return self.mode
