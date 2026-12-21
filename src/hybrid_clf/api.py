"""FastAPI service. Run: uvicorn hybrid_clf.api:create_app --factory"""
from __future__ import annotations

import threading
import time
from dataclasses import asdict

from fastapi import FastAPI, HTTPException, Query
from pydantic import BaseModel, Field, field_validator

from .config import AppConfig, load_config
from .logging_utils import DecisionLogger
from .router import Router
from .schemas import RoutingDecision
from .service import build_router


class ClassifyRequest(BaseModel):
    text: str = Field(max_length=100_000)

    @field_validator("text")
    @classmethod
    def _not_blank(cls, v: str) -> str:
        if not v.strip():
            raise ValueError("text must not be blank")
        return v


class BatchRequest(BaseModel):
    texts: list[str] = Field(min_length=1)

    @field_validator("texts")
    @classmethod
    def _none_blank(cls, v: list[str]) -> list[str]:
        if any(not isinstance(t, str) or not t.strip() for t in v):
            raise ValueError("every text must be a non-blank string")
        return v


class TraceItem(BaseModel):
    engine: str
    label: str | None
    confidence: float
    latency_ms: float


class ClassifyResponse(BaseModel):
    label: str | None
    confidence: float
    route: str
    reason: str
    degraded: bool
    latency_ms: float
    trace: list[TraceItem] | None = None


def _to_response(d: RoutingDecision, trace: bool) -> ClassifyResponse:
    extra = {}
    if trace:  # leave `trace` unset otherwise, so it is omitted from the JSON
        extra["trace"] = [TraceItem(engine=p.engine, label=p.label, confidence=p.confidence,
                                    latency_ms=p.latency_ms) for p in d.trace]
    return ClassifyResponse(label=d.label, confidence=d.confidence, route=d.route,
                            reason=d.reason, degraded=d.degraded, latency_ms=d.latency_ms, **extra)


def create_app(cfg: AppConfig | None = None, router: Router | None = None,
               logger: DecisionLogger | None = None) -> FastAPI:
    cfg = cfg or load_config()
    if router is None:
        router, engines = build_router(cfg)
    else:
        engines = {"regex": router.regex is not None, "ml": router.ml is not None,
                   "llm": router.llm is not None}
    logger = logger or DecisionLogger(cfg.api.log_path, cfg.api.log_text)
    lock = threading.Lock()  # router stats and LLM budget are shared mutable state
    counters = {"requests": 0, "items": 0, "wall_ms": 0.0}
    app = FastAPI(title="Hybrid log classifier", version="0.1.0")

    def run(texts: list[str]) -> list[RoutingDecision]:
        t0 = time.perf_counter()
        with lock:
            decisions = router.classify_batch(texts)
            counters["requests"] += 1
            counters["items"] += len(texts)
            counters["wall_ms"] += (time.perf_counter() - t0) * 1000
        for d, t in zip(decisions, texts):
            logger.log(d, t)
        return decisions

    @app.get("/health")
    def health() -> dict:
        return {"status": "ok", "engines": engines, "labels": cfg.labels}

    @app.post("/classify", response_model=ClassifyResponse, response_model_exclude_unset=True)
    def classify(req: ClassifyRequest, trace: bool = Query(False)) -> ClassifyResponse:
        return _to_response(run([req.text])[0], trace)

    @app.post("/classify/batch", response_model=list[ClassifyResponse], response_model_exclude_unset=True)
    def classify_batch(req: BatchRequest, trace: bool = Query(False)) -> list[ClassifyResponse]:
        if len(req.texts) > cfg.api.max_batch_size:
            raise HTTPException(413, f"Batch too large: max {cfg.api.max_batch_size} texts")
        return [_to_response(d, trace) for d in run(req.texts)]

    @app.get("/metrics")
    def metrics() -> dict:
        with lock:
            n = counters["items"]
            usage = getattr(router.llm, "usage", None)
            return {"requests": counters["requests"], "items": n,
                    "mean_wall_ms_per_item": counters["wall_ms"] / n if n else 0.0,
                    "router": dict(router.stats), "llm_usage": asdict(usage) if usage else None,
                    "engines": engines}

    return app
