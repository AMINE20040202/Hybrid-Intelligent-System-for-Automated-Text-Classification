import numpy as np
import pytest

from hybrid_clf.config import load_config
from hybrid_clf.data import load_dataset, make_synthetic, split_dataset
from hybrid_clf.engines.ml_engine import MLEngine
from hybrid_clf.preprocessing import Preprocessor


@pytest.fixture(scope="module")
def cfg():
    return load_config("config/default.yaml")


@pytest.fixture(scope="module")
def data(cfg):
    pre = Preprocessor(cfg.preprocessing)
    df = make_synthetic(300, cfg.labels, seed=0)
    df["text"] = df["text"].map(pre)
    return df


def test_fit_predict_valid_outputs(cfg, data):
    eng = MLEngine(cfg.ml, cfg.labels).fit(data["text"].tolist(), data["label"].tolist())
    p = eng.predict(data["text"].iloc[0])
    assert p.label in cfg.labels and 0 <= p.confidence <= 1
    assert 0 <= p.meta["entropy"] <= 1 and 0 <= p.meta["margin"] <= 1
    assert np.isclose(sum(p.meta["probs"].values()), 1.0)
    assert eng.predict_batch([]) == []


def test_unfitted_raises(cfg):
    with pytest.raises(RuntimeError):
        MLEngine(cfg.ml, cfg.labels).predict("x")


def test_rejects_unknown_labels_and_bad_input(cfg):
    eng = MLEngine(cfg.ml, cfg.labels)
    with pytest.raises(ValueError):
        eng.fit(["a", "b"], ["error", "nope"])
    with pytest.raises(ValueError):
        eng.fit(["a"], ["error", "info"])


def test_save_load_roundtrip(cfg, data, tmp_path):
    eng = MLEngine(cfg.ml, cfg.labels).fit(data["text"].tolist(), data["label"].tolist())
    path = eng.save(tmp_path / "m.joblib")
    loaded = MLEngine.load(cfg.ml, path)
    t = data["text"].tolist()[:10]
    assert [p.label for p in eng.predict_batch(t)] == [p.label for p in loaded.predict_batch(t)]
    with pytest.raises(FileNotFoundError):
        MLEngine.load(cfg.ml, tmp_path / "missing.joblib")


def test_calibrated_variant(cfg, data):
    ml = cfg.ml.model_copy(update={"calibrate": True})
    eng = MLEngine(ml, cfg.labels).fit(data["text"].tolist(), data["label"].tolist())
    assert abs(sum(eng.predict(data["text"].iloc[1]).meta["probs"].values()) - 1) < 1e-6


def test_split_is_stratified_and_loader_validates(cfg, tmp_path):
    df = make_synthetic(200, cfg.labels)
    tr, te = split_dataset(df, cfg)
    assert set(te["label"]) == set(df["label"])
    bad = tmp_path / "bad.csv"
    bad.write_text("text,label\nfoo,unknown_label\n")
    with pytest.raises(ValueError):
        load_dataset(bad, cfg)
    with pytest.raises(FileNotFoundError):
        load_dataset(tmp_path / "nope.csv", cfg)


def test_loader_cleans_rows(cfg, tmp_path):
    f = tmp_path / "ok.csv"
    f.write_text('text,label\n"hello world", info \n,error\n"  ",debug\n')
    df = load_dataset(f, cfg)
    assert df["label"].tolist() == ["info"]
