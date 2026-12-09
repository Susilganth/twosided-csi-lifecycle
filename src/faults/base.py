"""Empty Phase 0 interface stubs for Phase 1 fault injection."""

from __future__ import annotations

from abc import ABC, abstractmethod
from typing import Any, Dict


class FaultInjector(ABC):
    """Base interface for Phase 1 fault injectors (stub only in Phase 0)."""

    @abstractmethod
    def apply(self, payload_or_model: Any, config: Dict[str, Any]) -> Any:
        """Apply a configured fault to a payload, tensor, buffer, or model."""
        raise NotImplementedError("Fault injection is deferred to Phase 1.")


class LatentBitErrorFault(FaultInjector):
    """Stub: flips quantized payload bits between UE encoder and gNB decoder."""

    def apply(self, payload_or_model: Any, config: Dict[str, Any]) -> Any:
        raise NotImplementedError("Planned for Phase 1.")


class CoarseQuantizationFault(FaultInjector):
    """Stub: reduces effective bit-width / precision at the UE quantizer."""

    def apply(self, payload_or_model: Any, config: Dict[str, Any]) -> Any:
        raise NotImplementedError("Planned for Phase 1.")


class StaleReportFault(FaultInjector):
    """Stub: injects feedback delay via a temporal staleness buffer."""

    def apply(self, payload_or_model: Any, config: Dict[str, Any]) -> Any:
        raise NotImplementedError("Planned for Phase 1.")


class VersionMismatchFault(FaultInjector):
    """Stub: pairs an encoder checkpoint from version vA with a decoder from vB."""

    def apply(self, payload_or_model: Any, config: Dict[str, Any]) -> Any:
        raise NotImplementedError("Planned for Phase 1.")


class DistributionShiftFault(FaultInjector):
    """Stub: shifts input CSI distribution (e.g., UMi -> UMa or Sionna -> DeepMIMO)."""

    def apply(self, payload_or_model: Any, config: Dict[str, Any]) -> Any:
        raise NotImplementedError("Planned for Phase 1.")
