"""Log normalization: mask volatile tokens so patterns/models see stable text."""
from __future__ import annotations

import re

from .config import PreprocessingConfig

_TS = re.compile(r"\d{4}-\d{2}-\d{2}[T ]\d{2}:\d{2}:\d{2}(?:[.,]\d+)?(?:Z|[+-]\d{2}:?\d{2})?")
_UUID = re.compile(r"\b[0-9a-fA-F]{8}-(?:[0-9a-fA-F]{4}-){3}[0-9a-fA-F]{12}\b")
_IP = re.compile(r"\b\d{1,3}(?:\.\d{1,3}){3}\b")
_HEX = re.compile(r"\b0x[0-9a-fA-F]+\b")
_PATH = re.compile(r"(?:[A-Za-z]:\\|/)(?:[\w.\-]+[\\/])+[\w.\-]+")
_WS = re.compile(r"\s+")


class Preprocessor:
    """Configurable, deterministic text normalizer."""

    def __init__(self, cfg: PreprocessingConfig) -> None:
        self.cfg = cfg

    def __call__(self, text: str) -> str:
        if not isinstance(text, str):
            raise TypeError(f"Expected str, got {type(text).__name__}")
        c = self.cfg
        if c.mask_timestamps:
            text = _TS.sub("<TS>", text)
        if c.mask_ids:
            text = _UUID.sub("<UUID>", text)
            text = _IP.sub("<IP>", text)
            text = _HEX.sub("<HEX>", text)
        if c.mask_paths:
            text = _PATH.sub("<PATH>", text)
        text = _WS.sub(" ", text).strip()
        if c.lowercase:
            text = text.lower()
        return text[: c.max_chars]
