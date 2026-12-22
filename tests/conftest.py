"""Shared fixtures. A TINY randomly initialised BERT with a character-level vocab is built
locally so tests run offline and fast. They check mechanics (training, saving, calibration,
routing), NOT the accuracy of a real pretrained model."""
import string

import pytest
from transformers import BertConfig, BertModel, BertTokenizerFast

from hybrid_clf.config import load_config
from hybrid_clf.data import make_synthetic
from hybrid_clf.engines.bert_engine import BertEngine
from hybrid_clf.preprocessing import Preprocessor


@pytest.fixture(scope="session")
def base_cfg():
    return load_config("config/default.yaml")


@pytest.fixture(scope="session")
def tiny_bert_dir(tmp_path_factory):
    d = tmp_path_factory.mktemp("tiny_bert")
    chars = list(string.ascii_lowercase + string.digits + string.punctuation)
    vocab = ["[PAD]", "[UNK]", "[CLS]", "[SEP]", "[MASK]"] + chars + ["##" + c for c in chars]
    (d / "vocab.txt").write_text("\n".join(vocab), encoding="utf-8")
    BertTokenizerFast(vocab_file=str(d / "vocab.txt"), do_lower_case=True).save_pretrained(d)
    BertModel(BertConfig(vocab_size=len(vocab), hidden_size=32, num_hidden_layers=2,
                         num_attention_heads=2, intermediate_size=64,
                         max_position_embeddings=128)).save_pretrained(d)
    return d


@pytest.fixture(scope="session")
def bert_cfg(base_cfg, tiny_bert_dir):
    return base_cfg.ml.model_copy(update=dict(
        model_name=str(tiny_bert_dir), max_length=48, epochs=3, batch_size=16,
        predict_batch_size=8, learning_rate=3e-3, device="cpu"))


@pytest.fixture(scope="session")
def trained_bert(base_cfg, bert_cfg):
    pre = Preprocessor(base_cfg.preprocessing)
    df = make_synthetic(240, base_cfg.labels, seed=1)
    df["text"] = df["text"].map(pre)
    tr, va = df.iloc[:200], df.iloc[200:]
    return BertEngine(bert_cfg, base_cfg.labels).fit(
        tr["text"].tolist(), tr["label"].tolist(), va["text"].tolist(), va["label"].tolist())
