"""Wiring shared by the API and the dashboard."""
from __future__ import annotations

import os
from pathlib import Path

import pandas as pd

from .config import AppConfig
from .engines.bert_engine import BertEngine
from .engines.llm_engine import LLMEngine
from .engines.ml_engine import MLEngine
from .engines.regex_engine import RegexEngine
from .logging_utils import DecisionLogger
from .router import Router


def build_router(cfg: AppConfig, use_llm: bool | None = None,
                 model_path: str | Path | None = None) -> tuple[Router, dict[str, bool]]:
    """Build engines + router. The ML engine is optional (missing model file -> None);
    the LLM engine is created only when enabled and its API key is present."""
    regex = RegexEngine(cfg.regex)
    mp = Path(model_path or cfg.ml.model_path)
    ml = ml = (BertEngine.load(cfg.ml, mp) if mp.is_dir()
      else MLEngine.load(cfg.ml, mp) if mp.is_file() else None)
    if ml is not None:
        unknown = set(ml.pipeline.classes_) - set(cfg.labels)
        if unknown:
            raise ValueError(f"Model classes not in config labels: {sorted(unknown)}")
    llm = None
    if cfg.api.use_llm if use_llm is None else use_llm:
        env = cfg.llm.active.api_key_env
        if env and not os.environ.get(env):
            raise RuntimeError(f"LLM enabled but environment variable {env} is not set")
        llm = LLMEngine(cfg.llm, cfg.labels)
    return Router(cfg, regex, ml, llm), {"regex": True, "ml": ml is not None, "llm": llm is not None}


def classify_frame(router: Router, df: pd.DataFrame, text_col: str,
                   logger: DecisionLogger | None = None) -> pd.DataFrame:
    """Classify a DataFrame column. Empty/NaN cells are skipped (route='skipped')."""
    texts = df[text_col].fillna("").astype(str)
    idx = [i for i, t in enumerate(texts) if t.strip()]
    decisions = dict(zip(idx, router.classify_batch([texts.iloc[i] for i in idx])))
    rows = []
    for i in range(len(df)):
        d = decisions.get(i)
        if d is None:
            rows.append({"pred_label": None, "confidence": 0.0, "route": "skipped",
                         "reason": "empty_text", "degraded": False, "latency_ms": 0.0})
            continue
        if logger:
            logger.log(d, texts.iloc[i])
        rows.append({"pred_label": d.label, "confidence": d.confidence, "route": d.route,
                     "reason": d.reason, "degraded": d.degraded, "latency_ms": d.latency_ms})
    return pd.concat([df.reset_index(drop=True), pd.DataFrame(rows)], axis=1)
