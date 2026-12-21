"""Engine 1: rule-based classification for fixed patterns."""
from __future__ import annotations

import re
from time import perf_counter

from ..config import RegexConfig
from ..schemas import Prediction


class RegexEngine:
    """Abstains on no match; flags conflicts when several labels match."""

    name = "regex"

    def __init__(self, cfg: RegexConfig) -> None:
        self._cfg = cfg
        self._rules = [
            (r.label, r.name, re.compile(r.pattern, re.IGNORECASE)) for r in cfg.rules
        ]

    def predict(self, text: str) -> Prediction:
        t0 = perf_counter()
        hits = [(label, name) for label, name, rx in self._rules if rx.search(text)]
        latency = (perf_counter() - t0) * 1000
        if not hits:
            return Prediction(None, 0.0, self.name, latency_ms=latency)

        labels = list(dict.fromkeys(label for label, _ in hits))  # ordered unique
        ambiguous = len(labels) > 1
        return Prediction(
            label=labels[0],  # rule order = priority
            confidence=self._cfg.conflict_confidence if ambiguous else self._cfg.confidence,
            engine=self.name,
            matched=[name for _, name in hits],
            ambiguous=ambiguous,
            latency_ms=latency,
            meta={"candidate_labels": labels},
        )
