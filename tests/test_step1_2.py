import pytest

from hybrid_clf.config import AppConfig, load_config
from hybrid_clf.engines.regex_engine import RegexEngine
from hybrid_clf.preprocessing import Preprocessor


@pytest.fixture(scope="module")
def cfg():
    return load_config("config/default.yaml")


def test_preprocessing_masks(cfg):
    pre = Preprocessor(cfg.preprocessing)
    out = pre("2024-05-01 12:00:01,123 host 10.0.0.5 id=550e8400-e29b-41d4-a716-446655440000 at 0x7ffd /var/log/app.log")
    assert "<TS>" in out and "<IP>" in out and "<UUID>" in out and "<HEX>" in out and "<PATH>" in out


def test_preprocessing_truncates_and_validates(cfg):
    pre = Preprocessor(cfg.preprocessing)
    assert len(pre("a " * 5000)) <= cfg.preprocessing.max_chars
    with pytest.raises(TypeError):
        pre(None)  # type: ignore[arg-type]


def test_regex_single_match(cfg):
    p = RegexEngine(cfg.regex).predict("Traceback (most recent call last)")
    assert p.label == "error" and not p.ambiguous and p.confidence == cfg.regex.confidence


def test_regex_abstains(cfg):
    p = RegexEngine(cfg.regex).predict("user clicked the blue button")
    assert p.label is None and p.confidence == 0.0


def test_regex_conflict_flagged(cfg):
    p = RegexEngine(cfg.regex).predict("INFO: error handled, retrying")
    assert p.ambiguous and p.confidence == cfg.regex.conflict_confidence
    assert set(p.meta["candidate_labels"]) == {"error", "info"}


def test_config_rejects_unknown_label():
    with pytest.raises(ValueError):
        AppConfig.model_validate({
            "labels": ["a", "b"],
            "regex": {"rules": [{"name": "x", "label": "zzz", "pattern": "x"}]},
        })
