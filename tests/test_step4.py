import json
from types import SimpleNamespace

import pytest

from hybrid_clf.config import LLMConfig, ProviderConfig, load_config
from hybrid_clf.engines.llm_engine import LLMEngine, LLMEngineError

LABELS = ["error", "warning", "info", "debug", "security"]


def resp(content, pt=1000, ct=500):
    return SimpleNamespace(choices=[SimpleNamespace(message=SimpleNamespace(content=content))],
                           usage=SimpleNamespace(prompt_tokens=pt, completion_tokens=ct))


class FakeClient:
    """Plays back a queue of responses; an Exception item is raised."""
    def __init__(self, items):
        self.items, self.calls = list(items), []
        self.chat = SimpleNamespace(completions=SimpleNamespace(create=self._create))

    def _create(self, **kw):
        self.calls.append(kw)
        item = self.items.pop(0)
        if isinstance(item, Exception):
            raise item
        return item


def make(items, **llm_updates):
    cfg = load_config("config/default.yaml").llm
    prov = cfg.active.model_copy(update={"price_in_per_1m": 1.0, "price_out_per_1m": 2.0})
    cfg = cfg.model_copy(update={"providers": {**cfg.providers, cfg.provider: prov}, **llm_updates})
    sleeps = []
    client = FakeClient(items)
    return LLMEngine(cfg, LABELS, client=client, sleep=sleeps.append), client, sleeps


def test_happy_path_and_cost():
    eng, client, _ = make([resp('{"label": "security", "confidence": 0.93}')])
    p = eng.predict("Failed password for root")
    assert (p.label, p.engine) == ("security", "llm") and p.confidence == pytest.approx(0.93)
    assert eng.usage.calls == 1 and eng.usage.prompt_tokens == 1000
    assert eng.usage.cost_usd == pytest.approx(0.002)  # 1000*1/1e6 + 500*2/1e6
    assert client.calls[0]["response_format"] == {"type": "json_object"}


def test_tolerates_fences_and_case_and_missing_confidence():
    eng, _, _ = make([resp('```json\n{"label": "ERROR"}\n```')])
    p = eng.predict("x")
    assert p.label == "error" and p.confidence == eng.cfg.default_confidence


def test_confidence_clamped():
    eng, _, _ = make([resp('{"label": "info", "confidence": 7}')])
    assert eng.predict("x").confidence == 1.0


def test_retry_on_bad_label_then_success_with_backoff():
    eng, client, sleeps = make([resp('{"label": "nonsense"}'), resp('{"label": "debug", "confidence": 0.7}')])
    p = eng.predict("x")
    assert p.label == "debug" and p.meta["attempts"] == 2
    assert sleeps == [eng.cfg.retry_backoff_s]
    assert eng.usage.errors == 1 and eng.usage.calls == 2  # both responses were paid for


def test_retry_on_api_exception():
    eng, _, _ = make([ConnectionError("boom"), resp('{"label": "warning", "confidence": 0.6}')])
    assert eng.predict("x").label == "warning"


def test_all_attempts_fail_raises():
    eng, client, sleeps = make([TimeoutError("t")] * 3)
    with pytest.raises(LLMEngineError):
        eng.predict("x")
    assert len(client.calls) == 3 and len(sleeps) == 2 and eng.usage.errors == 3


def test_input_truncated_and_marked_as_data():
    eng, client, _ = make([resp('{"label": "info"}')], max_input_chars=10)
    eng.predict("A" * 500)
    msgs = client.calls[0]["messages"]
    assert msgs[1]["content"].count("A") == 10
    assert "untrusted" in msgs[0]["content"]


def test_missing_api_key_raises_without_retry(monkeypatch):
    monkeypatch.delenv("DEEPSEEK_API_KEY", raising=False)
    cfg = load_config("config/default.yaml").llm
    eng = LLMEngine(cfg, LABELS)  # no client -> would build a real one
    with pytest.raises(LLMEngineError, match="DEEPSEEK_API_KEY"):
        eng.predict("x")
    assert eng.usage.errors == 0


def test_unknown_provider_rejected():
    with pytest.raises(ValueError):
        LLMConfig(provider="nope", providers={"a": ProviderConfig(base_url="u", model="m")})
