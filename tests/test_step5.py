import pytest

from hybrid_clf.config import load_config
from hybrid_clf.engines.llm_engine import LLMEngineError, LLMUsage
from hybrid_clf.router import Router
from hybrid_clf.schemas import Prediction


class StubRegex:
    name = "regex"
    def __init__(self, label=None, ambiguous=False):
        self.label, self.ambiguous = label, ambiguous
    def predict(self, text):
        if self.label is None:
            return Prediction(None, 0.0, "regex")
        return Prediction(self.label, 0.4 if self.ambiguous else 0.99, "regex", ambiguous=self.ambiguous)


class StubML:
    name = "ml"
    def __init__(self, label="info", conf=0.95, entropy=0.1, margin=0.8):
        self.args, self.calls = (label, conf, entropy, margin), []
    def predict_batch(self, texts):
        self.calls.append(list(texts))
        l, c, e, m = self.args
        return [Prediction(l, c, "ml", meta={"entropy": e, "margin": m}) for _ in texts]


class StubLLM:
    name = "llm"
    def __init__(self, label="security", fail=False, cost=0.01):
        self.label, self.fail, self.cost = label, fail, cost
        self.usage, self.calls = LLMUsage(), 0
    def predict(self, text):
        if self.fail:
            raise LLMEngineError("down")
        self.calls += 1
        self.usage.calls += 1
        self.usage.cost_usd += self.cost
        return Prediction(self.label, 0.9, "llm")


def make(regex=None, ml=None, llm=None, **router):
    cfg = load_config("config/default.yaml")
    cfg = cfg.model_copy(update={"router": cfg.router.model_copy(update=router)})
    return Router(cfg, regex or StubRegex(), ml, llm)


def test_regex_short_circuits_everything():
    ml, llm = StubML(), StubLLM()
    d = make(StubRegex("error"), ml, llm).classify("boom")
    assert (d.label, d.route, d.reason) == ("error", "regex", "regex_match")
    assert ml.calls == [] and llm.calls == 0


def test_ambiguous_regex_goes_to_ml():
    d = make(StubRegex("error", ambiguous=True), StubML("info"), StubLLM()).classify("x")
    assert (d.route, d.label, d.reason) == ("ml", "info", "ml_confident")


def test_ambiguous_regex_accepted_when_configured():
    d = make(StubRegex("error", ambiguous=True), StubML(), StubLLM(), regex_accept_ambiguous=True).classify("x")
    assert d.route == "regex"


@pytest.mark.parametrize("kw", [dict(conf=0.5), dict(entropy=0.9), dict(margin=0.01)])
def test_uncertain_ml_escalates_to_llm(kw):
    llm = StubLLM("security")
    d = make(ml=StubML(**kw), llm=llm).classify("odd")
    assert (d.route, d.label, d.reason) == ("llm", "security", "ml_uncertain")
    assert llm.calls == 1 and [p.engine for p in d.trace] == ["regex", "ml", "llm"]


@pytest.mark.parametrize("text", ["a" * 900, "l1\nl2\nl3\nl4\nl5\nl6\nl7"])
def test_complex_input_escalates_even_if_ml_confident(text):
    d = make(ml=StubML(), llm=StubLLM()).classify(text)
    assert (d.route, d.reason) == ("llm", "complex_input")


def test_call_budget_exhaustion_degrades_to_ml():
    llm = StubLLM()
    r = make(ml=StubML(conf=0.3), llm=llm, max_llm_calls=1)
    d1, d2 = r.classify("a"), r.classify("b")
    assert d1.route == "llm" and not d1.degraded
    assert (d2.route, d2.reason, d2.degraded) == ("ml", "budget_exhausted", True)
    assert llm.calls == 1
    r.reset_budget()
    assert r.classify("c").route == "llm"


def test_cost_budget():
    llm = StubLLM(cost=0.01)
    r = make(ml=StubML(conf=0.3), llm=llm, max_llm_cost_usd=0.01)
    assert r.classify("a").route == "llm"
    assert r.classify("b").reason == "budget_exhausted"


def test_llm_error_falls_back_degraded():
    d = make(ml=StubML("debug", conf=0.3), llm=StubLLM(fail=True)).classify("x")
    assert (d.route, d.label, d.reason, d.degraded) == ("ml", "debug", "llm_error", True)


def test_no_llm_or_disabled_is_not_degraded():
    for r in (make(ml=StubML(conf=0.3)), make(ml=StubML(conf=0.3), llm=StubLLM(), use_llm=False)):
        d = r.classify("x")
        assert (d.route, d.reason, d.degraded) == ("ml", "llm_disabled", False)


def test_no_ml_uses_llm_else_regex_else_none():
    assert make(llm=StubLLM()).classify("x").reason == "no_ml_engine"
    d = make(StubRegex("warning", ambiguous=True)).classify("x")
    assert (d.route, d.label) == ("regex", "warning")
    d = make().classify("x")
    assert (d.route, d.label, d.confidence) == ("none", None, 0.0)


def test_batch_makes_one_ml_call_for_unresolved_items_only():
    class MixedRegex(StubRegex):
        def predict(self, text):
            return Prediction("error" if "boom" in text else None, 0.99 if "boom" in text else 0.0, "regex")
    ml = StubML()
    ds = make(MixedRegex(), ml, StubLLM()).classify_batch(["boom 1", "hello", "boom 2", "world"])
    assert [d.route for d in ds] == ["regex", "ml", "regex", "ml"]
    assert len(ml.calls) == 1 and ml.calls[0] == ["hello", "world"]


def test_stats_and_latency():
    r = make(ml=StubML(conf=0.3), llm=StubLLM(fail=True))
    r.classify("a"); r.classify("b")
    assert r.stats["total"] == 2 and r.stats["ml"] == 2 and r.stats["degraded"] == 2


def test_threshold_validation():
    from pydantic import ValidationError
    from hybrid_clf.config import RouterConfig
    with pytest.raises(ValidationError):
        RouterConfig(ml_min_confidence=1.5)
