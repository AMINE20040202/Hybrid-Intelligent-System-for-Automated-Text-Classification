import numpy as np
import pandas as pd
import pytest

from hybrid_clf.config import MLConfig, load_config
from hybrid_clf.data import load_dataset, make_synthetic, split_dataset, split_validation
from hybrid_clf.engines.bert_engine import BertEngine
from hybrid_clf.preprocessing import Preprocessor


@pytest.fixture(scope="module")
def cfg():
    return load_config("config/default.yaml")


@pytest.fixture(scope="module")
def data(cfg):
    pre = Preprocessor(cfg.preprocessing)
    df = make_synthetic(60, cfg.labels, seed=0)
    df["text"] = df["text"].map(pre)
    return df


# ---------- data ----------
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
    assert load_dataset(f, cfg)["label"].tolist() == ["info"]


def test_validation_split_sizes_and_rare_class_fallback(cfg):
    df = make_synthetic(100, cfg.labels)
    tr, va = split_validation(df, cfg)
    assert len(va) == round(len(df) * cfg.ml.val_size) and len(tr) + len(va) == len(df)
    rare = pd.DataFrame({"text": [f"t{i}" for i in range(21)], "label": ["info"] * 20 + ["debug"]})
    assert len(split_validation(rare, cfg)[1]) > 0  # singleton class: stratify fails, fallback works


def test_ml_config_validation():
    with pytest.raises(ValueError):
        MLConfig(class_weight="bogus")
    with pytest.raises(ValueError):
        MLConfig(learning_rate=0)


# ---------- BERT engine ----------
def test_predictions_are_valid(cfg, trained_bert):
    texts = ["Traceback boom %d" % i for i in range(20)]  # 20 > predict_batch_size -> several batches
    preds = trained_bert.predict_batch(texts)
    assert len(preds) == 20 and trained_bert.predict_batch([]) == []
    p = preds[0]
    assert p.label in cfg.labels and p.engine == "bert" and 0 <= p.confidence <= 1
    assert 0 <= p.meta["entropy"] <= 1 and 0 <= p.meta["margin"] <= 1
    assert np.isclose(sum(p.meta["probs"].values()), 1.0)
    assert set(p.meta["probs"]) == set(cfg.labels)


def test_training_reduces_loss_and_fits_temperature(trained_bert):
    h = trained_bert.history
    assert len(h) == 3 and h[-1]["train_loss"] < h[0]["train_loss"]
    assert {"val_loss", "val_acc"} <= set(h[0])
    assert 0.05 <= trained_bert.temperature <= 20.0


def test_unfitted_raises(bert_cfg, cfg):
    with pytest.raises(RuntimeError):
        BertEngine(bert_cfg, cfg.labels).predict("x")


def test_fit_input_validation(bert_cfg, cfg):
    eng = BertEngine(bert_cfg, cfg.labels)
    with pytest.raises(ValueError):
        eng.fit(["a", "b"], ["error", "nope"])
    with pytest.raises(ValueError):
        eng.fit(["a"], ["error", "info"])
    with pytest.raises(ValueError):
        eng.fit(["a"], ["error"], ["b"], None)
    with pytest.raises(ValueError):
        eng.fit(["a"], ["error"], ["b"], ["nope"])


def test_no_validation_means_no_calibration(bert_cfg, cfg, data):
    c = bert_cfg.model_copy(update={"epochs": 1})
    eng = BertEngine(c, cfg.labels).fit(data["text"].tolist(), data["label"].tolist())
    assert eng.temperature == 1.0 and "val_loss" not in eng.history[0]


def test_save_load_roundtrip(cfg, trained_bert, bert_cfg, tmp_path):
    path = trained_bert.save(tmp_path / "m")
    loaded = BertEngine.load(bert_cfg, path)
    t = ["Traceback boom", "Failed password for root", "Server listening on port 80"]
    a, b = trained_bert.predict_batch(t), loaded.predict_batch(t)
    assert [p.label for p in a] == [p.label for p in b]
    assert np.allclose([p.confidence for p in a], [p.confidence for p in b], atol=1e-5)
    assert loaded.temperature == pytest.approx(trained_bert.temperature) and loaded.labels == cfg.labels
    with pytest.raises(FileNotFoundError):
        BertEngine.load(bert_cfg, tmp_path / "missing")


def test_training_is_reproducible(bert_cfg, cfg, data):
    c = bert_cfg.model_copy(update={"epochs": 1})
    runs = [BertEngine(c, cfg.labels).fit(data["text"].tolist(), data["label"].tolist())
            .predict(data["text"].iloc[0]).meta["probs"] for _ in range(2)]
    assert all(np.isclose(runs[0][l], runs[1][l], atol=1e-5) for l in cfg.labels)


def test_balanced_class_weights(bert_cfg, cfg):
    import torch
    eng = BertEngine(bert_cfg, cfg.labels)
    w = eng._class_weights(torch.tensor([0, 0, 0, 1]))
    assert w[1] > w[0] and w[2] == 0  # rare class up-weighted, absent class ignored
    assert BertEngine(bert_cfg.model_copy(update={"class_weight": None}), cfg.labels)._class_weights(torch.tensor([0])) is None
