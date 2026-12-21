"""Engine 2a: TF-IDF + Logistic Regression for variable patterns."""
from __future__ import annotations

from pathlib import Path
from time import perf_counter

import joblib
import numpy as np
from sklearn.calibration import CalibratedClassifierCV
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import FeatureUnion, Pipeline

from ..config import MLConfig
from ..schemas import Prediction


class MLEngine:
    """Expects *preprocessed* text. Confidence = max class probability;
    `meta` carries normalized entropy (0..1) and top-2 margin for the router."""

    name = "ml"

    def __init__(self, cfg: MLConfig, labels: list[str]) -> None:
        self.cfg = cfg
        self.labels = list(labels)
        self.pipeline: Pipeline | None = None

    def _build(self) -> Pipeline:
        t, lr = self.cfg.tfidf, self.cfg.logreg
        features = FeatureUnion([
            ("word", TfidfVectorizer(analyzer="word", ngram_range=t.word_ngram_range,
                                     min_df=t.min_df, sublinear_tf=t.sublinear_tf)),
            ("char", TfidfVectorizer(analyzer="char_wb", ngram_range=t.char_ngram_range,
                                     min_df=t.min_df, sublinear_tf=t.sublinear_tf)),
        ])
        clf = LogisticRegression(C=lr.C, max_iter=lr.max_iter, class_weight=lr.class_weight,
                                 random_state=self.cfg.random_state)
        if self.cfg.calibrate:
            clf = CalibratedClassifierCV(clf, cv=self.cfg.calibration_cv, method="sigmoid")
        return Pipeline([("features", features), ("clf", clf)])

    def fit(self, texts: list[str], y: list[str]) -> "MLEngine":
        if len(texts) != len(y) or not texts:
            raise ValueError("texts and y must be non-empty and equal length")
        unknown = set(y) - set(self.labels)
        if unknown:
            raise ValueError(f"Unknown labels in training data: {sorted(unknown)}")
        if self.cfg.calibrate:
            _, counts = np.unique(y, return_counts=True)
            if counts.min() < self.cfg.calibration_cv:
                raise ValueError("Too few samples per class for calibration_cv")
        self.pipeline = self._build().fit(texts, y)
        return self

    def _require_fitted(self) -> Pipeline:
        if self.pipeline is None:
            raise RuntimeError("MLEngine is not fitted or loaded")
        return self.pipeline

    def predict_batch(self, texts: list[str]) -> list[Prediction]:
        pipe = self._require_fitted()
        if not texts:
            return []
        t0 = perf_counter()
        proba = pipe.predict_proba(texts)
        classes = pipe.classes_
        per_item_ms = (perf_counter() - t0) * 1000 / len(texts)

        k = len(classes)
        out = []
        for p in proba:
            order = np.argsort(p)[::-1]
            ent = float(-(p * np.log(np.clip(p, 1e-12, 1))).sum() / np.log(k)) if k > 1 else 0.0
            out.append(Prediction(
                label=str(classes[order[0]]), confidence=float(p[order[0]]), engine=self.name,
                latency_ms=per_item_ms,
                meta={"entropy": ent, "margin": float(p[order[0]] - p[order[1]]) if k > 1 else 1.0,
                      "probs": {str(c): float(v) for c, v in zip(classes, p)}}))
        return out

    def predict(self, text: str) -> Prediction:
        return self.predict_batch([text])[0]

    def save(self, path: str | Path | None = None) -> Path:
        p = Path(path or self.cfg.model_path)
        p.parent.mkdir(parents=True, exist_ok=True)
        joblib.dump({"pipeline": self._require_fitted(), "labels": self.labels}, p)
        return p

    @classmethod
    def load(cls, cfg: MLConfig, path: str | Path | None = None) -> "MLEngine":
        p = Path(path or cfg.model_path)
        if not p.is_file():
            raise FileNotFoundError(f"Model file not found: {p}")
        blob = joblib.load(p)
        eng = cls(cfg, blob["labels"])
        eng.pipeline = blob["pipeline"]
        return eng
