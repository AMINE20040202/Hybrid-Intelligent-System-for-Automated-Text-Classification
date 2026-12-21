"""Decision router: Regex -> ML -> LLM cascade using pattern match, uncertainty,
input complexity and an LLM call/cost budget."""
from __future__ import annotations

from collections import Counter
from typing import Any

from .config import AppConfig
from .engines.llm_engine import LLMEngineError
from .preprocessing import Preprocessor
from .schemas import Prediction, RoutingDecision


class Router:
    """Engines are injected: `regex.predict(text)`, `ml.predict_batch(texts)`,
    `llm.predict(text)` + `llm.usage` (calls, cost_usd). `ml` and `llm` are optional."""

    def __init__(self, cfg: AppConfig, regex: Any, ml: Any = None, llm: Any = None,
                 preprocessor: Preprocessor | None = None) -> None:
        self.rc = cfg.router
        self.regex, self.ml, self.llm = regex, ml, llm
        self.pre = preprocessor or Preprocessor(cfg.preprocessing)
        self.stats: Counter[str] = Counter()
        self.reset_budget()

    # -- budget ----------------------------------------------------------
    def reset_budget(self) -> None:
        """Start a new budget window (limits apply to usage after this call)."""
        u = getattr(self.llm, "usage", None)
        self._base_calls = u.calls if u else 0
        self._base_cost = u.cost_usd if u else 0.0

    def _budget_exhausted(self) -> bool:
        u, rc = self.llm.usage, self.rc
        if rc.max_llm_calls is not None and u.calls - self._base_calls >= rc.max_llm_calls:
            return True
        return rc.max_llm_cost_usd is not None and u.cost_usd - self._base_cost >= rc.max_llm_cost_usd

    # -- predicates ------------------------------------------------------
    def _regex_ok(self, p: Prediction) -> bool:
        return p.label is not None and (not p.ambiguous or self.rc.regex_accept_ambiguous)

    def _ml_confident(self, p: Prediction) -> bool:
        rc = self.rc
        return (p.confidence >= rc.ml_min_confidence
                and p.meta.get("entropy", 0.0) <= rc.ml_max_entropy
                and p.meta.get("margin", 1.0) >= rc.ml_min_margin)

    def _is_complex(self, raw: str) -> bool:
        # computed on RAW text: preprocessing collapses newlines
        return len(raw) > self.rc.complex_max_chars or raw.count("\n") + 1 > self.rc.complex_max_lines

    # -- decision --------------------------------------------------------
    def _finish(self, pred: Prediction | None, route: str, reason: str, degraded: bool,
                trace: list[Prediction]) -> RoutingDecision:
        d = RoutingDecision(
            label=pred.label if pred else None, confidence=pred.confidence if pred else 0.0,
            route=route if pred else "none", reason=reason, degraded=degraded, trace=trace,
            latency_ms=sum(p.latency_ms for p in trace))
        self.stats["total"] += 1
        self.stats[d.route] += 1
        self.stats["degraded"] += int(degraded)
        return d

    def _decide(self, raw: str, clean: str, rx: Prediction, ml: Prediction | None) -> RoutingDecision:
        if self._regex_ok(rx):
            return self._finish(rx, "regex", "regex_match", False, [rx])

        trace = [rx] + ([ml] if ml else [])
        complex_ = self._is_complex(raw)
        if ml is not None and not complex_ and self._ml_confident(ml):
            return self._finish(ml, "ml", "ml_confident", False, trace)

        reason = "complex_input" if complex_ else ("no_ml_engine" if ml is None else "ml_uncertain")
        fallback, fb_route = (ml, "ml") if ml is not None else (
            (rx, "regex") if rx.label is not None else (None, "none"))

        if self.llm is None or not self.rc.use_llm:
            return self._finish(fallback, fb_route, "llm_disabled", False, trace)
        if self._budget_exhausted():
            return self._finish(fallback, fb_route, "budget_exhausted", True, trace)
        try:
            lp = self.llm.predict(clean)
        except LLMEngineError:
            return self._finish(fallback, fb_route, "llm_error", True, trace)
        return self._finish(lp, "llm", reason, False, trace + [lp])

    def classify_batch(self, texts: list[str]) -> list[RoutingDecision]:
        """Regex for all, ONE batched ML call for the rest, LLM only where escalated."""
        clean = [self.pre(t) for t in texts]
        rx = [self.regex.predict(c) for c in clean]
        need = [i for i, p in enumerate(rx) if not self._regex_ok(p)]
        ml: dict[int, Prediction] = {}
        if self.ml is not None and need:
            ml = dict(zip(need, self.ml.predict_batch([clean[i] for i in need])))
        return [self._decide(texts[i], clean[i], rx[i], ml.get(i)) for i in range(len(texts))]

    def classify(self, text: str) -> RoutingDecision:
        return self.classify_batch([text])[0]
