"""Shared data structures."""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any


@dataclass
class Prediction:
    """Output of any engine. `label=None` means the engine abstains."""
    label: str | None
    confidence: float
    engine: str
    matched: list[str] = field(default_factory=list)
    ambiguous: bool = False
    latency_ms: float = 0.0
    meta: dict[str, Any] = field(default_factory=dict)


@dataclass
class RoutingDecision:
    """Final router output. `route` is the engine that produced the label
    (regex | ml | llm | none); `trace` holds every engine prediction consulted."""
    label: str | None
    confidence: float
    route: str
    reason: str
    degraded: bool = False
    trace: list[Prediction] = field(default_factory=list)
    latency_ms: float = 0.0
