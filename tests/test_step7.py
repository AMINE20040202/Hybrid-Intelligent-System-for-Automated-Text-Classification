import json
from pathlib import Path

import pandas as pd
import pytest
import yaml
from fastapi.testclient import TestClient
from streamlit.testing.v1 import AppTest

from hybrid_clf.api import create_app
from hybrid_clf.config import load_config
from hybrid_clf.data import make_synthetic
from hybrid_clf.engines.llm_engine import LLMUsage
from hybrid_clf.engines.regex_engine import RegexEngine
from hybrid_clf.logging_utils import DecisionLogger
from hybrid_clf.preprocessing import Preprocessor
from hybrid_clf.router import Router
from hybrid_clf.schemas import Prediction
from hybrid_clf.service import build_router, classify_frame


@pytest.fixture(scope="module")
def cfg():
    return load_config("config/default.yaml")


@pytest.fixture(scope="module")
def ml(trained_bert):
    return trained_bert


class StubLLM:
    def __init__(self):
        self.usage = LLMUsage()
    def predict(self, text):
        self.usage.calls += 1
        return Prediction("security", 0.9, "llm", latency_ms=1.0)


def client(cfg, ml, tmp_path, llm=None, log_text=False, **api):
    cfg = cfg.model_copy(update={"api": cfg.api.model_copy(update={"log_path": str(tmp_path / "l.jsonl"),
                                                                    "log_text": log_text, **api})})
    router = Router(cfg, RegexEngine(cfg.regex), ml, llm)
    return TestClient(create_app(cfg, router)), cfg


def test_health(cfg, ml, tmp_path):
    c, _ = client(cfg, ml, tmp_path)
    r = c.get("/health").json()
    assert r["status"] == "ok" and r["engines"] == {"regex": True, "ml": True, "llm": False}
    assert r["labels"] == cfg.labels


def test_classify_regex_hit_and_trace(cfg, ml, tmp_path):
    c, _ = client(cfg, ml, tmp_path)
    r = c.post("/classify", json={"text": "Traceback (most recent call last)"}).json()
    assert (r["label"], r["route"]) == ("error", "regex") and "trace" not in r
    t = c.post("/classify?trace=true", json={"text": "Traceback (most recent call last)"}).json()
    assert t["trace"][0]["engine"] == "regex"


@pytest.mark.parametrize("body", [{"text": ""}, {"text": "   "}, {}, {"text": 5}])
def test_classify_validation(cfg, ml, tmp_path, body):
    c, _ = client(cfg, ml, tmp_path)
    assert c.post("/classify", json=body).status_code == 422


def test_batch_order_validation_and_limit(cfg, ml, tmp_path):
    c, _ = client(cfg, ml, tmp_path, max_batch_size=3)
    texts = ["Traceback boom", "Failed password for root", "Disk usage deprecated"]
    r = c.post("/classify/batch", json={"texts": texts}).json()
    assert [x["label"] for x in r] == ["error", "security", "warning"]
    assert c.post("/classify/batch", json={"texts": []}).status_code == 422
    assert c.post("/classify/batch", json={"texts": ["ok", " "]}).status_code == 422
    assert c.post("/classify/batch", json={"texts": ["a"] * 4}).status_code == 413


def test_metrics_counts_and_llm_usage(cfg, ml, tmp_path):
    llm = StubLLM()
    cfg2 = cfg.model_copy(update={"router": cfg.router.model_copy(update={"ml_min_confidence": 1.0})})
    c, _ = client(cfg2, ml, tmp_path, llm=llm)
    c.post("/classify", json={"text": "Traceback boom"})          # regex
    c.post("/classify", json={"text": "unknown weird thing"})     # ML unsure -> LLM
    m = c.get("/metrics").json()
    assert m["requests"] == 2 and m["items"] == 2 and m["router"]["llm"] == 1
    assert m["llm_usage"]["calls"] == 1 and m["engines"]["llm"] is True


def test_no_ml_unresolved_returns_null_label(cfg, tmp_path):
    c, _ = client(cfg, None, tmp_path)
    r = c.post("/classify", json={"text": "user clicked the blue button"})
    assert r.status_code == 200 and r.json()["label"] is None and r.json()["route"] == "none" and "trace" not in r.json()


def test_logging_privacy_default(cfg, ml, tmp_path):
    c, _ = client(cfg, ml, tmp_path)
    c.post("/classify", json={"text": "secret Traceback"})
    rec = json.loads((tmp_path / "l.jsonl").read_text().splitlines()[0])
    assert "text" not in rec and rec["n_chars"] == len("secret Traceback") and rec["route"] == "regex"


def test_logging_text_opt_in(cfg, ml, tmp_path):
    c, _ = client(cfg, ml, tmp_path, log_text=True)
    c.post("/classify", json={"text": "Traceback x"})
    assert json.loads((tmp_path / "l.jsonl").read_text())["text"] == "Traceback x"


def test_build_router_without_model_and_llm_key(cfg, tmp_path, monkeypatch):
    router, status = build_router(cfg, model_path=tmp_path / "none")
    assert status == {"regex": True, "ml": False, "llm": False}
    monkeypatch.delenv("DEEPSEEK_API_KEY", raising=False)
    with pytest.raises(RuntimeError, match="DEEPSEEK_API_KEY"):
        build_router(cfg, use_llm=True, model_path=tmp_path / "none")
    monkeypatch.setenv("DEEPSEEK_API_KEY", "x")
    assert build_router(cfg, use_llm=True, model_path=tmp_path / "none")[1]["llm"] is True


def test_build_router_loads_saved_model(cfg, ml, tmp_path):
    path = ml.save(tmp_path / "bert")
    assert build_router(cfg, model_path=path)[1]["ml"] is True


def test_classify_frame_skips_empty_and_logs(cfg, ml, tmp_path):
    router = Router(cfg, RegexEngine(cfg.regex), ml)
    log = DecisionLogger(tmp_path / "f.jsonl")
    df = pd.DataFrame({"text": ["Traceback boom", None, "  ", "Failed password for root"], "k": [1, 2, 3, 4]})
    out = classify_frame(router, df, "text", log)
    assert out["pred_label"].tolist()[0::3] == ["error", "security"] and out["pred_label"].isna().tolist()[1:3] == [True, True]
    assert out["route"].tolist()[1:3] == ["skipped", "skipped"] and out["k"].tolist() == [1, 2, 3, 4]
    assert len((tmp_path / "f.jsonl").read_text().splitlines()) == 2


def test_dashboard_runs_and_classifies(cfg, tmp_path, monkeypatch):
    # isolate from any real trained model / logs on this machine
    iso = cfg.model_copy(update={"ml": cfg.ml.model_copy(update={"model_dir": str(tmp_path / "no_model")}),
                                 "api": cfg.api.model_copy(update={"log_path": str(tmp_path / "d.jsonl")})})
    (tmp_path / "c.yaml").write_text(yaml.safe_dump(iso.model_dump()))
    monkeypatch.setenv("HYBRID_CLF_CONFIG", str(tmp_path / "c.yaml"))
    at = AppTest.from_file(str(Path(__file__).resolve().parent.parent / "dashboard" / "app.py"), default_timeout=30).run()
    assert not at.exception
    at.text_area(key="single_text").input("Traceback (most recent call last)")
    at.button(key="single_btn").click().run()
    assert not at.exception
    assert any(m.value == "error" for m in at.metric)
