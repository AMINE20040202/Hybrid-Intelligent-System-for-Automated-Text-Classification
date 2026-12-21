"""Train the ML engine and save the model + a fixed held-out test split."""
import argparse
import json
from pathlib import Path

from sklearn.metrics import classification_report

from hybrid_clf.config import load_config
from hybrid_clf.data import load_dataset, make_synthetic, split_dataset
from hybrid_clf.engines.ml_engine import MLEngine
from hybrid_clf.preprocessing import Preprocessor


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="config/default.yaml")
    ap.add_argument("--data", help="CSV with text,label columns; omit for DEV synthetic data")
    ap.add_argument("--text-col", default="text")
    ap.add_argument("--label-col", default="label")
    ap.add_argument("--synthetic-n", type=int, default=1000)
    a = ap.parse_args()

    cfg = load_config(a.config)
    if a.data:
        df = load_dataset(a.data, cfg, a.text_col, a.label_col)
    else:
        print("WARNING: using synthetic DEV data; metrics are NOT research results.")
        df = make_synthetic(a.synthetic_n, cfg.labels, seed=cfg.ml.random_state)

    train, test = split_dataset(df, cfg)
    pre = Preprocessor(cfg.preprocessing)
    eng = MLEngine(cfg.ml, cfg.labels).fit([pre(t) for t in train["text"]], train["label"].tolist())

    preds = [p.label for p in eng.predict_batch([pre(t) for t in test["text"]])]
    print(classification_report(test["label"], preds, zero_division=0))

    print("Model saved:", eng.save())
    out = Path(cfg.ml.test_split_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    test.to_csv(out, index=False)  # reused by all approaches for a fair comparison
    print("Test split saved:", out)
    # provenance, so evaluation can flag DEV (synthetic) data automatically
    meta = {"source": a.data or "synthetic_dev", "dev_data": not a.data,
            "n_total": len(df), "n_train": len(train), "n_test": len(test)}
    out.with_name("split_meta.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
