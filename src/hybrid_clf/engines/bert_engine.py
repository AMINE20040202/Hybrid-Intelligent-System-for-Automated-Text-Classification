"""Engine 2: fine-tuned BERT classifier for variable patterns (the router's "ml" tier)."""
from __future__ import annotations

import json
import logging
import math
import random
from pathlib import Path
from time import perf_counter

import numpy as np
import torch
from torch import nn
from transformers import AutoModelForSequenceClassification, AutoTokenizer, get_linear_schedule_with_warmup

from ..config import MLConfig
from ..schemas import Prediction

log = logging.getLogger(__name__)
META_FILE = "hybrid_meta.json"


class BertEngine:
    """Expects *preprocessed* text. Confidence = max softmax probability (after optional
    temperature scaling fitted on a validation split). `meta` carries normalized entropy
    (0..1) and the top-2 margin for the router."""

    name = "bert"

    def __init__(self, cfg: MLConfig, labels: list[str]) -> None:
        self.cfg = cfg
        self.labels = list(labels)
        self.label2id = {l: i for i, l in enumerate(self.labels)}
        self.max_length = cfg.max_length
        self.temperature = 1.0
        self.history: list[dict] = []
        self.model = None
        self.tokenizer = None
        self._device = torch.device(cfg.device or ("cuda" if torch.cuda.is_available() else "cpu"))

    # -- helpers ---------------------------------------------------------
    def _require_fitted(self) -> None:
        if self.model is None or self.tokenizer is None:
            raise RuntimeError("BertEngine is not fitted or loaded")

    def _encode(self, texts: list[str]) -> dict[str, torch.Tensor]:
        enc = self.tokenizer(texts, truncation=True, max_length=self.max_length,
                             padding=True, return_tensors="pt")
        return {k: v.to(self._device) for k, v in enc.items()}

    def _logits(self, texts: list[str]) -> torch.Tensor:
        """Raw logits (n, k) on CPU, computed in batches."""
        self._require_fitted()
        self.model.eval()
        out = []
        bs = self.cfg.predict_batch_size
        with torch.inference_mode():
            for i in range(0, len(texts), bs):
                out.append(self.model(**self._encode(texts[i:i + bs])).logits.float().cpu())
        return torch.cat(out) if out else torch.empty(0, len(self.labels))

    def _targets(self, y: list[str]) -> torch.Tensor:
        return torch.tensor([self.label2id[l] for l in y], dtype=torch.long)

    def _check_labels(self, y: list[str], what: str) -> None:
        unknown = set(y) - set(self.labels)
        if unknown:
            raise ValueError(f"Unknown labels in {what} data: {sorted(unknown)}")

    def _class_weights(self, targets: torch.Tensor) -> torch.Tensor | None:
        if self.cfg.class_weight != "balanced":
            return None
        k = len(self.labels)
        counts = torch.bincount(targets, minlength=k).float()
        w = torch.where(counts > 0, len(targets) / (k * counts.clamp(min=1)), torch.zeros(1))
        return w.to(self._device)

    def _fit_temperature(self, val_texts: list[str], val_y: list[str]) -> float:
        """Scalar temperature minimizing validation NLL (post-hoc calibration)."""
        logits, y = self._logits(val_texts), self._targets(val_y)
        log_t = torch.zeros(1, requires_grad=True)
        opt = torch.optim.LBFGS([log_t], lr=0.1, max_iter=50)

        def closure():
            opt.zero_grad()
            loss = nn.functional.cross_entropy(logits / log_t.exp(), y)
            loss.backward()
            return loss

        opt.step(closure)
        t = float(log_t.detach().exp().clamp(0.05, 20.0))
        return t if math.isfinite(t) else 1.0

    # -- training --------------------------------------------------------
    def fit(self, texts: list[str], y: list[str], val_texts: list[str] | None = None,
            val_y: list[str] | None = None) -> "BertEngine":
        c = self.cfg
        if len(texts) != len(y) or not texts:
            raise ValueError("texts and y must be non-empty and equal length")
        self._check_labels(y, "training")
        if (val_texts is None) != (val_y is None) or (val_texts and len(val_texts) != len(val_y)):
            raise ValueError("val_texts and val_y must be given together with equal length")
        if val_y:
            self._check_labels(val_y, "validation")

        random.seed(c.random_state)
        np.random.seed(c.random_state)
        torch.manual_seed(c.random_state)

        self.max_length = c.max_length
        self.tokenizer = AutoTokenizer.from_pretrained(c.model_name)
        self.model = AutoModelForSequenceClassification.from_pretrained(
            c.model_name, num_labels=len(self.labels),
            id2label=dict(enumerate(self.labels)), label2id=self.label2id).to(self._device)

        targets, n = self._targets(y), len(texts)
        loss_fn = nn.CrossEntropyLoss(weight=self._class_weights(targets))
        opt = torch.optim.AdamW(self.model.parameters(), lr=c.learning_rate, weight_decay=c.weight_decay)
        total = math.ceil(n / c.batch_size) * c.epochs
        sched = get_linear_schedule_with_warmup(opt, int(c.warmup_ratio * total), total)
        gen = torch.Generator().manual_seed(c.random_state)

        self.history = []
        for epoch in range(c.epochs):
            self.model.train()
            perm = torch.randperm(n, generator=gen).tolist()
            losses = []
            for i in range(0, n, c.batch_size):
                idx = perm[i:i + c.batch_size]
                logits = self.model(**self._encode([texts[j] for j in idx])).logits
                loss = loss_fn(logits, targets[idx].to(self._device))
                opt.zero_grad()
                loss.backward()
                nn.utils.clip_grad_norm_(self.model.parameters(), 1.0)
                opt.step()
                sched.step()
                losses.append(loss.item())
            rec = {"epoch": epoch + 1, "train_loss": float(np.mean(losses))}
            if val_texts:
                vl = self._logits(val_texts)
                vt = self._targets(val_y)
                rec["val_loss"] = float(nn.functional.cross_entropy(vl, vt))
                rec["val_acc"] = float((vl.argmax(1) == vt).float().mean())
            self.history.append(rec)
            log.info("epoch %s", rec)

        self.temperature = 1.0
        if c.calibrate_temperature and val_texts:
            self.temperature = self._fit_temperature(val_texts, val_y)
        self.model.eval()
        return self

    # -- inference -------------------------------------------------------
    def predict_batch(self, texts: list[str]) -> list[Prediction]:
        self._require_fitted()
        if not texts:
            return []
        t0 = perf_counter()
        proba = torch.softmax(self._logits(texts) / self.temperature, dim=-1).numpy()
        per_item_ms = (perf_counter() - t0) * 1000 / len(texts)

        k = len(self.labels)
        out = []
        for p in proba:
            order = np.argsort(p)[::-1]
            ent = float(-(p * np.log(np.clip(p, 1e-12, 1))).sum() / np.log(k)) if k > 1 else 0.0
            out.append(Prediction(
                label=self.labels[order[0]], confidence=float(p[order[0]]), engine=self.name,
                latency_ms=per_item_ms,
                meta={"entropy": ent, "margin": float(p[order[0]] - p[order[1]]) if k > 1 else 1.0,
                      "probs": {l: float(v) for l, v in zip(self.labels, p)}}))
        return out

    def predict(self, text: str) -> Prediction:
        return self.predict_batch([text])[0]

    # -- persistence -----------------------------------------------------
    def save(self, path: str | Path | None = None) -> Path:
        self._require_fitted()
        p = Path(path or self.cfg.model_dir)
        p.mkdir(parents=True, exist_ok=True)
        self.model.save_pretrained(p)
        self.tokenizer.save_pretrained(p)
        (p / META_FILE).write_text(json.dumps({
            "labels": self.labels, "temperature": self.temperature, "max_length": self.max_length,
            "base_model": self.cfg.model_name, "history": self.history}, indent=2), encoding="utf-8")
        return p

    @classmethod
    def load(cls, cfg: MLConfig, path: str | Path | None = None) -> "BertEngine":
        p = Path(path or cfg.model_dir)
        if not (p / META_FILE).is_file():
            raise FileNotFoundError(f"BERT model directory not found or incomplete: {p}")
        meta = json.loads((p / META_FILE).read_text(encoding="utf-8"))
        eng = cls(cfg, meta["labels"])
        eng.temperature, eng.max_length = float(meta["temperature"]), int(meta["max_length"])
        eng.history = meta.get("history", [])
        eng.tokenizer = AutoTokenizer.from_pretrained(p)
        eng.model = AutoModelForSequenceClassification.from_pretrained(p).to(eng._device).eval()
        return eng
