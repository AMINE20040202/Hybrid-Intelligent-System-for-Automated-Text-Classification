"""Compare Regex-only, ML-only, LLM-only and Hybrid on the saved test split."""
import argparse
import json
import os
import platform
import sys
from datetime import datetime
from pathlib import Path

import sklearn

from hybrid_clf.config import load_config
from hybrid_clf.data import load_dataset
from hybrid_clf.engines.llm_engine import LLMEngine
from hybrid_clf.engines.regex_engine import RegexEngine
from hybrid_clf.evaluation.compare import (evaluate, hybrid, llm_only, ml_only, regex_only,
                                           save_report, summary_table)
from hybrid_clf.preprocessing import Preprocessor
from hybrid_clf.router import Router

ALL = ("regex", "ml", "llm", "hybrid")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="config/default.yaml")
    ap.add_argument("--split", help="test CSV (default: ml.test_split_path from config)")
    ap.add_argument("--approaches", default="regex,ml,hybrid", help=f"comma list from {ALL}")
    ap.add_argument("--use-llm", action="store_true", help="enable real LLM calls (needs API key; costs money)")
    ap.add_argument("--limit", type=int, help="evaluate a random subset of N rows (all approaches, same rows)")
    ap.add_argument("--track-memory", action="store_true", help="tracemalloc peak (slows timing)")
    ap.add_argument("--out", default="reports")
    a = ap.parse_args()

    cfg = load_config(a.config)
    names = [n.strip() for n in a.approaches.split(",") if n.strip()]
    bad = set(names) - set(ALL)
    if bad:
        sys.exit(f"Unknown approaches: {sorted(bad)}")
    if "llm" in names and not a.use_llm:
        print("Skipping 'llm': pass --use-llm to enable real API calls.")
        names.remove("llm")

    split = Path(a.split or cfg.ml.test_split_path)
    df = load_dataset(split, cfg)
    if a.limit and a.limit < len(df):
        df = df.sample(a.limit, random_state=cfg.ml.random_state).reset_index(drop=True)
    texts, y = df["text"].tolist(), df["label"].tolist()

    meta_path = split.with_name("split_meta.json")
    split_meta = json.loads(meta_path.read_text()) if meta_path.is_file() else {}
    dev = bool(split_meta.get("dev_data", True))  # unknown provenance -> treat as DEV
    if dev:
        print("WARNING: DEV/synthetic or unknown-provenance data. Results are NOT research results.")

    pre = Preprocessor(cfg.preprocessing)
    regex = RegexEngine(cfg.regex)
    ml = None
    if {"ml", "hybrid"} & set(names):
        if not (Path(cfg.ml.model_dir) / "hybrid_meta.json").is_file():
            sys.exit(f"BERT model not found in {cfg.ml.model_dir}. Run scripts/train_bert.py first.")
        from hybrid_clf.engines.bert_engine import BertEngine  # lazy: importing torch is slow
        ml = BertEngine.load(cfg.ml)

    llm = None
    if a.use_llm:
        prov = cfg.llm.active
        if prov.api_key_env and not os.environ.get(prov.api_key_env):
            sys.exit(f"--use-llm needs the {prov.api_key_env} environment variable")
        if prov.price_in_per_1m == 0 and prov.price_out_per_1m == 0:
            print("WARNING: provider prices are 0.0 in config; estimated cost will show 0.")
        llm = LLMEngine(cfg.llm, cfg.labels)

    router = Router(cfg, regex, ml, llm, pre)
    router.reset_budget()
    builders = {"regex": lambda: regex_only(regex, pre), "ml": lambda: ml_only(ml, pre),
                "llm": lambda: llm_only(llm, pre), "hybrid": lambda: hybrid(router)}
    report = evaluate({n: builders[n]() for n in names}, texts, y, cfg.labels, llm=llm,
                      track_memory=a.track_memory)

    meta = {"timestamp": datetime.now().isoformat(timespec="seconds"), "split": str(split),
            "n_evaluated": len(df), "dev_data": dev, "split_meta": split_meta,
            "hybrid_uses_llm": llm is not None, "ml_model": cfg.ml.model_name, "llm_provider": cfg.llm.provider if llm else None,
            "llm_model": cfg.llm.active.model if llm else None, "router": cfg.router.model_dump(),
            "python": platform.python_version(), "sklearn": sklearn.__version__}
    paths = save_report(report, meta, a.out)

    import pandas as pd
    with pd.option_context("display.width", 200, "display.max_columns", 30, "display.float_format", "{:.4f}".format):
        print(summary_table(report).drop(columns=["peak_py_mem_mb"] if not a.track_memory else []))
    print("Saved:", paths["json"], "|", paths["summary_csv"])


if __name__ == "__main__":
    main()
