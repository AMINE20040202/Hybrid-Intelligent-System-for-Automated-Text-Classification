"""Fine-tune the BERT engine, save it, and save a fixed held-out test split."""
import argparse
import json
import logging
from pathlib import Path

from sklearn.metrics import classification_report

from hybrid_clf.config import load_config
from hybrid_clf.data import load_dataset, make_synthetic, split_dataset, split_validation
from hybrid_clf.engines.bert_engine import BertEngine
from hybrid_clf.preprocessing import Preprocessor


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="config/default.yaml")
    ap.add_argument("--data", help="CSV with text,label columns; omit for DEV synthetic data")
    ap.add_argument("--text-col", default="text")
    ap.add_argument("--label-col", default="label")
    ap.add_argument("--synthetic-n", type=int, default=600)
    ap.add_argument("--model-name", help="override ml.model_name (HF id or local dir)")
    ap.add_argument("--epochs", type=int, help="override ml.epochs")
    ap.add_argument("--device", help="override ml.device (cpu or cuda)")
    a = ap.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(message)s")

    cfg = load_config(a.config)
    over = {k: v for k, v in {"model_name": a.model_name, "epochs": a.epochs, "device": a.device}.items() if v}
    cfg = cfg.model_copy(update={"ml": cfg.ml.model_copy(update=over)})

    if a.data:
        df = load_dataset(a.data, cfg, a.text_col, a.label_col)
    else:
        print("WARNING: using synthetic DEV data; metrics are NOT research results.")
        df = make_synthetic(a.synthetic_n, cfg.labels, seed=cfg.ml.random_state)

    train_full, test = split_dataset(df, cfg)
    train, val = split_validation(train_full, cfg)
    pre = Preprocessor(cfg.preprocessing)
    prep = lambda s: [pre(t) for t in s["text"]]  # noqa: E731

    print(f"Fine-tuning {cfg.ml.model_name}: {len(train)} train, {len(val)} val, {len(test)} test rows")
    eng = BertEngine(cfg.ml, cfg.labels).fit(prep(train), train["label"].tolist(),
                                             prep(val), val["label"].tolist())
    print("Temperature:", round(eng.temperature, 4))

    preds = [p.label for p in eng.predict_batch(prep(test))]
    print(classification_report(test["label"], preds, zero_division=0))

    print("Model saved:", eng.save())
    out = Path(cfg.ml.test_split_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    test.to_csv(out, index=False)  # reused by all approaches for a fair comparison
    print("Test split saved:", out)
    meta = {"source": a.data or "synthetic_dev", "dev_data": not a.data, "n_total": len(df),
            "n_train": len(train), "n_val": len(val), "n_test": len(test),
            "ml_model": cfg.ml.model_name, "temperature": eng.temperature, "history": eng.history}
    out.with_name("split_meta.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
