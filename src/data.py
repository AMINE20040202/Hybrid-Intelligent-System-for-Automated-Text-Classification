"""Dataset loading, splitting, and a DEV-ONLY synthetic generator."""
from __future__ import annotations

import random
from pathlib import Path

import pandas as pd
from sklearn.model_selection import train_test_split

from .config import AppConfig


def load_dataset(path: str | Path, cfg: AppConfig,
                 text_col: str = "text", label_col: str = "label") -> pd.DataFrame:
    """Load a CSV, drop empty rows, and validate labels against the config."""
    p = Path(path)
    if not p.is_file():
        raise FileNotFoundError(f"Dataset not found: {p}")
    df = pd.read_csv(p, usecols=[text_col, label_col]).rename(
        columns={text_col: "text", label_col: "label"})
    df = df.dropna().astype(str)
    df["label"] = df["label"].str.strip()
    df = df[df["text"].str.strip() != ""].reset_index(drop=True)
    if df.empty:
        raise ValueError("Dataset is empty after cleaning")
    unknown = set(df["label"]) - set(cfg.labels)
    if unknown:
        raise ValueError(f"Dataset has labels not in config: {sorted(unknown)}")
    return df


def split_dataset(df: pd.DataFrame, cfg: AppConfig) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Stratified train/test split driven by config."""
    return train_test_split(df, test_size=cfg.ml.test_size, stratify=df["label"],
                            random_state=cfg.ml.random_state)


# ---- DEV ONLY: synthetic data to exercise the pipeline, NOT for research results ----
_TEMPLATES = {
    "error": ["Connection to {h} timed out after {n}s", "Unhandled exception in worker {n}: NullPointerException",
              "Failed to write {p}: no space left on device", "Database query failed with code {n}",
              "Service {h} crashed unexpectedly, exit code {n}", "Cannot open socket to {h}:{n}"],
    "warning": ["Disk usage at {n}% on {p}", "Retrying request to {h} (attempt {n})",
                "Config key legacy_mode is deprecated", "Response time {n}ms exceeds threshold",
                "Memory usage high on {h}: {n}%", "Slow query detected: {n}ms"],
    "info": ["Worker {n} registered with scheduler", "Server listening on port {n}",
             "Job {n} completed successfully", "User session started for client {h}",
             "Loaded {n} records from {p}", "Cache warmed in {n}ms"],
    "debug": ["cache miss for key user:{n}", "entering function parse_line with args={n}",
              "payload size={n} bytes, headers parsed", "query plan selected index idx_{n}",
              "thread pool size set to {n}", "variable state={n} after loop iteration"],
    "security": ["Failed password for root from {h}", "Multiple login attempts from {h} blocked",
                 "Invalid token presented by client {h}", "Access denied to {p} for user {n}",
                 "Suspicious payload detected from {h}", "Permission denied: {p}"],
}
_TAGS = {"error": "ERROR", "warning": "WARN", "info": "INFO", "debug": "DEBUG"}


def make_synthetic(n: int, labels: list[str], seed: int = 0, tag_prob: float = 0.3) -> pd.DataFrame:
    """Generate templated logs. Labels without templates are skipped."""
    rng = random.Random(seed)
    usable = [l for l in labels if l in _TEMPLATES]
    if not usable:
        raise ValueError("No synthetic templates for the configured labels")
    rows = []
    for i in range(n):
        label = usable[i % len(usable)]
        body = rng.choice(_TEMPLATES[label]).format(
            h=f"host{rng.randint(1, 20)}.local", n=rng.randint(1, 9999),
            p=rng.choice(["/var/log/app.log", "/dev/sda1", "C:\\data\\out.txt"]))
        tag = f"[{_TAGS[label]}] " if label in _TAGS and rng.random() < tag_prob else ""
        ts = f"2024-05-{rng.randint(1, 28):02d} {rng.randint(0, 23):02d}:{rng.randint(0, 59):02d}:{rng.randint(0, 59):02d} "
        rows.append({"text": f"{ts}{tag}{body}", "label": label})
    return pd.DataFrame(rows)


def split_validation(df: pd.DataFrame, cfg: AppConfig) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Split the training part into (train, validation). Falls back to an unstratified
    split when some class is too rare to stratify."""
    kw = dict(test_size=cfg.ml.val_size, random_state=cfg.ml.random_state)
    try:
        return train_test_split(df, stratify=df["label"], **kw)
    except ValueError:
        return train_test_split(df, **kw)
