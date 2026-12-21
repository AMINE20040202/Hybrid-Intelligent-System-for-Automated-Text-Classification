import json
import time

import numpy as np
import pytest
from sklearn.metrics import accuracy_score, classification_report

from hybrid_clf.config import load_config
from hybrid_clf.engines.llm_engine import LLMEngineError, LLMUsage
from hybrid_clf.evaluation.compare import (evaluate, hybrid, llm_only, ml_only, regex_only,
                                           save_report, summary_table)
from hybrid_clf.evaluation.metrics import NONE_LABEL, compute_metrics
from hybrid_clf.evaluation.profiler import latency_stats, profile
from hybrid_clf.preprocessing import Preprocessor
from hybrid_clf.router import Router
from hybrid_clf.schemas import Prediction

LABELS = ["error", "warning", "info"]


# ---------- metrics ----------
def test_metrics_match_sklearn():
    yt = ["error", "error", "warning", "info", "info", "info"]
    yp = ["error", "warning", "warning", "info", "error", "info"]
    m = compute_metrics(yt, yp, LABELS)
    ref = classification_report(yt, yp, labels=LABELS, output_dict=True, zero_division=0)
    assert m["accuracy"] == pytest.approx(accuracy_score(yt, yp))
    assert m["macro"]["f1"] == pytest.approx(ref["macro avg"]["f1-score"])
    assert m["weighted"]["f1"] == pytest.approx(ref["weighted avg"]["f1-score"])
    for l in LABELS:
        assert m["per_class"][l]["precision"] == pytest.approx(ref[l]["precision"])
        assert m["per_class"][l]["support"] == ref[l]["support"]
    assert np.array(m["confusion"]["matrix"]).sum() == len(yt)


def test_abstentions_count_as_errors():
    m = compute_metrics(["error", "info"], [None, "info"], LABELS)
    assert m["accuracy"] == 0.5 and m["coverage"] == 0.5
    assert m["confusion"]["cols_pred"][-1] == NONE_LABEL
    assert m["confusion"]["matrix"][0][-1] == 1          # error row, <none> column
    assert m["per_class"]["error"]["recall"] == 0.0


def test_macro_ignores_labels_without_support():
    m = compute_metrics(["error", "error"], ["error", "error"], LABELS)
    assert m["macro"]["f1"] == 1.0


def test_metrics_input_validation():
    with pytest.raises(ValueError):
        compute_metrics(["a"], [], LABELS)
    with pytest.raises(ValueError):
        compute_metrics([], [], LABELS)


# ---------- profiler ----------
def test_profile_times_and_throughput():
    with profile(10) as p:
        time.sleep(0.05)
    assert p.wall_s >= 0.05 and p.throughput_per_s == pytest.approx(10 / p.wall_s)
    assert p.mean_latency_ms == pytest.approx(1000 * p.wall_s / 10)
    assert p.peak_py_mem_mb is None


def test_profile_memory_tracking():
    with profile(1, track_memory=True) as p:
        _ = bytearray(5 * 2**20)
    assert p.peak_py_mem_mb >= 5


def test_latency_stats():
    s = latency_stats([1, 2, 3, 4, 100])
    assert s["p50"] == 3 and s["max"] == 100 and s["mean"] == pytest.approx(22)
    assert latency_stats([])["p95"] == 0.0


# ---------- compare ----------
class RX:
    def predict(self, t):
        return Prediction("error" if "boom" in t else None, 0.99 if "boom" in t else 0.0, "regex", latency_ms=0.1)


class ML:
    def predict_batch(self, texts):
        return [Prediction("info", 0.9, "ml", latency_ms=0.2, meta={"entropy": 0.1, "margin": 0.8}) for _ in texts]


class LLM:
    def __init__(self, fail_on=()):
        self.usage, self.fail_on = LLMUsage(), fail_on
    def predict(self, t):
        if any(f in t for f in self.fail_on):
            self.usage.errors += 1
            raise LLMEngineError("x")
        self.usage.calls += 1
        self.usage.cost_usd += 0.5
        return Prediction("warning", 0.9, "llm", latency_ms=5.0)


@pytest.fixture()
def setup():
    cfg = load_config("config/default.yaml")
    cfg = cfg.model_copy(update={"labels": LABELS})
    pre = Preprocessor(cfg.preprocessing)
    llm = LLM()
    router = Router(cfg, RX(), ML(), llm, pre)
    return cfg, pre, llm, router


def test_four_way_comparison(setup):
    cfg, pre, llm, router = setup
    texts = ["boom one", "hello", "boom two", "world"]
    y = ["error", "info", "error", "warning"]
    router.rc = router.rc.model_copy(update={"ml_min_confidence": 0.95})  # force ML->LLM escalation
    rep = evaluate({"regex": regex_only(RX(), pre), "ml": ml_only(ML(), pre),
                    "llm": llm_only(llm, pre), "hybrid": hybrid(router)},
                   texts, y, LABELS, llm=llm)
    assert set(rep) == {"regex", "ml", "llm", "hybrid"}
    assert rep["regex"]["metrics"]["coverage"] == 0.5 and rep["regex"]["llm"]["calls"] == 0
    assert rep["ml"]["metrics"]["accuracy"] == 0.25 and rep["ml"]["llm"]["calls"] == 0
    assert rep["llm"]["llm"]["calls"] == 4 and rep["llm"]["llm"]["cost_usd"] == pytest.approx(2.0)
    h = rep["hybrid"]
    assert h["llm"]["calls"] == 2                       # only the two non-regex items
    assert h["metrics"]["accuracy"] == 0.75             # 2 regex hits right; LLM stub right on "world", wrong on "hello"
    assert sum(h["route_share"].values()) == pytest.approx(1.0)


def test_llm_only_failures_become_abstentions(setup):
    cfg, pre, _, _ = setup
    llm = LLM(fail_on=("bad",))
    rep = evaluate({"llm": llm_only(llm, pre)}, ["ok", "bad"], ["warning", "warning"], LABELS, llm=llm)
    assert rep["llm"]["metrics"]["coverage"] == 0.5 and rep["llm"]["llm"]["errors"] == 1
    assert rep["llm"]["route_share"]["none"] == 0.5


def test_evaluate_validates_inputs(setup):
    _, pre, _, _ = setup
    with pytest.raises(ValueError):
        evaluate({"r": regex_only(RX(), pre)}, ["a"], [], LABELS)
    with pytest.raises(RuntimeError):
        evaluate({"bad": lambda texts: []}, ["a"], ["error"], LABELS)


def test_summary_and_save(setup, tmp_path):
    _, pre, _, _ = setup
    rep = evaluate({"regex": regex_only(RX(), pre), "ml": ml_only(ML(), pre)},
                   ["boom", "x"], ["error", "info"], LABELS)
    df = summary_table(rep)
    assert list(df.index) == ["regex", "ml"] and {"accuracy", "macro_f1", "llm_cost_usd"} <= set(df.columns)
    paths = save_report(rep, {"dev_data": True}, tmp_path)
    data = json.loads(paths["json"].read_text())
    assert data["meta"]["dev_data"] is True and set(data["results"]) == {"regex", "ml"}
    assert paths["summary_csv"].is_file()
