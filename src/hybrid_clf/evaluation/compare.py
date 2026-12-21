"""Run Regex-only, ML-only, LLM-only and Hybrid on the SAME texts and compare."""
from __future__ import annotations

import json
from collections import Counter
from dataclasses import asdict, dataclass
from datetime import datetime
from pathlib import Path
from typing import Any, Callable, Sequence

import pandas as pd

from ..engines.llm_engine import LLMEngineError
from ..preprocessing import Preprocessor
from .metrics import compute_metrics
from .profiler import latency_stats, profile


@dataclass
class Outcome:
    label: str | None
    route: str
    latency_ms: float
    degraded: bool = False


Approach = Callable[[list[str]], list[Outcome]]


def regex_only(regex: Any, pre: Preprocessor) -> Approach:
    """Highest-priority matching rule; abstains (None) when nothing matches."""
    def run(texts: list[str]) -> list[Outcome]:
        preds = [regex.predict(pre(t)) for t in texts]
        return [Outcome(p.label, "regex", p.latency_ms) for p in preds]
    return run


def ml_only(ml: Any, pre: Preprocessor) -> Approach:
    def run(texts: list[str]) -> list[Outcome]:
        return [Outcome(p.label, "ml", p.latency_ms) for p in ml.predict_batch([pre(t) for t in texts])]
    return run


def llm_only(llm: Any, pre: Preprocessor) -> Approach:
    """One LLM call per item; failures after retries become abstentions (None)."""
    def run(texts: list[str]) -> list[Outcome]:
        out = []
        for t in texts:
            try:
                p = llm.predict(pre(t))
                out.append(Outcome(p.label, "llm", p.latency_ms))
            except LLMEngineError:
                out.append(Outcome(None, "llm", 0.0))
        return out
    return run


def hybrid(router: Any) -> Approach:
    def run(texts: list[str]) -> list[Outcome]:
        return [Outcome(d.label, d.route, d.latency_ms, d.degraded) for d in router.classify_batch(texts)]
    return run


_USAGE_FIELDS = ("calls", "errors", "prompt_tokens", "completion_tokens", "cost_usd")


def _snapshot(llm: Any) -> dict[str, float]:
    u = getattr(llm, "usage", None)
    return {f: getattr(u, f) for f in _USAGE_FIELDS} if u else dict.fromkeys(_USAGE_FIELDS, 0)


def evaluate(approaches: dict[str, Approach], texts: list[str], y_true: list[str],
             labels: list[str], llm: Any = None, track_memory: bool = False) -> dict[str, dict]:
    """Run every approach on identical inputs. LLM usage is measured per approach
    as the usage delta, so regex/ML runs show zero LLM calls."""
    if len(texts) != len(y_true) or not texts:
        raise ValueError("texts and y_true must be non-empty and equal length")
    report: dict[str, dict] = {}
    for name, run in approaches.items():
        before = _snapshot(llm)
        with profile(len(texts), track_memory) as prof:
            outs = run(texts)
        after = _snapshot(llm)
        if len(outs) != len(texts):
            raise RuntimeError(f"Approach '{name}' returned {len(outs)} outputs for {len(texts)} inputs")
        routes = Counter(o.route if o.label is not None else "none" for o in outs)
        report[name] = {
            "metrics": compute_metrics(y_true, [o.label for o in outs], labels),
            "profile": asdict(prof),
            "engine_latency_ms": latency_stats([o.latency_ms for o in outs]),
            "route_share": {k: v / len(outs) for k, v in routes.items()},
            "degraded": sum(o.degraded for o in outs),
            "llm": {f: after[f] - before[f] for f in _USAGE_FIELDS},
        }
    return report


def summary_table(report: dict[str, dict]) -> pd.DataFrame:
    """One row per approach with the headline numbers."""
    rows = []
    for name, r in report.items():
        m, p = r["metrics"], r["profile"]
        rows.append({
            "approach": name, "accuracy": m["accuracy"], "macro_precision": m["macro"]["precision"],
            "macro_recall": m["macro"]["recall"], "macro_f1": m["macro"]["f1"], "coverage": m["coverage"],
            "mean_latency_ms": p["mean_latency_ms"], "p95_engine_latency_ms": r["engine_latency_ms"]["p95"],
            "throughput_per_s": p["throughput_per_s"], "cpu_util_pct": p["cpu_util_pct"],
            "rss_mb": p["rss_mb"], "peak_py_mem_mb": p["peak_py_mem_mb"],
            "llm_calls": r["llm"]["calls"], "llm_cost_usd": r["llm"]["cost_usd"],
            "degraded": r["degraded"]})
    return pd.DataFrame(rows).set_index("approach")


def save_report(report: dict[str, dict], meta: dict, out_dir: str | Path) -> dict[str, Path]:
    """Write <out>/eval_<ts>.json (full) and eval_<ts>_summary.csv (headline table)."""
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    ts = datetime.now().strftime("%Y%m%d_%H%M%S")
    jpath, cpath = out / f"eval_{ts}.json", out / f"eval_{ts}_summary.csv"
    jpath.write_text(json.dumps({"meta": meta, "results": report}, indent=2), encoding="utf-8")
    summary_table(report).to_csv(cpath)
    return {"json": jpath, "summary_csv": cpath}
