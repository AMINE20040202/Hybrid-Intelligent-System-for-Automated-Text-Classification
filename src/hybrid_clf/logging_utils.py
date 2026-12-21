"""Structured per-classification logging (JSON lines)."""
from __future__ import annotations

import json
import threading
from datetime import datetime, timezone
from pathlib import Path

from .schemas import RoutingDecision


class DecisionLogger:
    """Appends one JSON line per decision. Raw text is NOT stored unless `log_text`."""

    def __init__(self, path: str | Path, log_text: bool = False) -> None:
        self.path, self.log_text = Path(path), log_text
        self._lock = threading.Lock()

    def log(self, d: RoutingDecision, text: str) -> None:
        rec = {"ts": datetime.now(timezone.utc).isoformat(timespec="seconds"),
               "label": d.label, "confidence": round(d.confidence, 4), "route": d.route,
               "reason": d.reason, "degraded": d.degraded,
               "latency_ms": round(d.latency_ms, 4), "n_chars": len(text)}
        if self.log_text:
            rec["text"] = text
        try:
            with self._lock:
                self.path.parent.mkdir(parents=True, exist_ok=True)
                with self.path.open("a", encoding="utf-8") as f:
                    f.write(json.dumps(rec, ensure_ascii=False) + "\n")
        except OSError:  # logging must never break classification
            pass
