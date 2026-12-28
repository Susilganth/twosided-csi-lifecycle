"""Common interface and result container for Phase 1 fault injectors."""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass
from typing import Any, Dict


VALID_TRUE_CAUSES = {"feedback_path", "encoder", "decoder", "environment"}


@dataclass
class FaultOutput:
    """Container returned by every FaultInjector.apply() call."""

    value: Any
    metadata: Dict[str, Any]

    def __post_init__(self) -> None:
        cause = self.metadata.get("true_cause")
        if cause not in VALID_TRUE_CAUSES:
            raise ValueError(f"Invalid true_cause={cause!r}; must be one of {VALID_TRUE_CAUSES}")


class FaultInjector(ABC):
    """Base interface for Phase 1 fault injectors."""

    fault_type: str = "base"
    true_cause: str = "feedback_path"

    @abstractmethod
    def apply(self, payload_or_model: Any, config: Dict[str, Any]) -> FaultOutput:
        """Apply a deterministic fault given config['seed'] and return FaultOutput."""
        raise NotImplementedError
