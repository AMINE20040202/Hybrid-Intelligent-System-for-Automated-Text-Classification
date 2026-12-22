"""Typed configuration loader."""
from __future__ import annotations

import os
import re
from pathlib import Path

import yaml
from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

DEFAULT_CONFIG_PATH = "config/default.yaml"
CONFIG_ENV_VAR = "HYBRID_CLF_CONFIG"


class PreprocessingConfig(BaseModel):
    lowercase: bool = False
    mask_timestamps: bool = True
    mask_ids: bool = True
    mask_paths: bool = True
    max_chars: int = Field(2000, gt=0)


class RegexRule(BaseModel):
    name: str
    label: str
    pattern: str

    @field_validator("pattern")
    @classmethod
    def _compiles(cls, v: str) -> str:
        re.compile(v)  # raises re.error on invalid pattern
        return v


class RegexConfig(BaseModel):
    confidence: float = Field(0.99, ge=0, le=1)
    conflict_confidence: float = Field(0.40, ge=0, le=1)
    rules: list[RegexRule] = []


class MLConfig(BaseModel):
    """The ML tier is a fine-tuned BERT-style encoder classifier."""
    model_config = ConfigDict(protected_namespaces=())  # allow `model_name`, `model_dir`

    model_dir: str = "models/bert_engine"
    test_split_path: str = "data/processed/test.csv"
    test_size: float = Field(0.2, gt=0, lt=1)
    val_size: float = Field(0.1, gt=0, lt=1)
    random_state: int = 42
    model_name: str = "bert-base-uncased"   # HF hub id or local directory
    max_length: int = Field(128, gt=0)
    epochs: int = Field(3, gt=0)
    batch_size: int = Field(16, gt=0)
    predict_batch_size: int = Field(64, gt=0)
    learning_rate: float = Field(2e-5, gt=0)
    weight_decay: float = Field(0.01, ge=0)
    warmup_ratio: float = Field(0.1, ge=0, lt=1)
    class_weight: str | None = "balanced"
    calibrate_temperature: bool = True
    device: str | None = None               # None = cuda if available, else cpu

    @field_validator("class_weight")
    @classmethod
    def _cw(cls, v: str | None) -> str | None:
        if v not in (None, "balanced"):
            raise ValueError("class_weight must be null or 'balanced'")
        return v


class ProviderConfig(BaseModel):
    base_url: str
    model: str
    api_key_env: str | None = None
    price_in_per_1m: float = Field(0.0, ge=0)
    price_out_per_1m: float = Field(0.0, ge=0)


class LLMConfig(BaseModel):
    provider: str = "deepseek"
    providers: dict[str, ProviderConfig] = {}
    temperature: float = Field(0.0, ge=0)
    max_tokens: int = Field(60, gt=0)
    timeout_s: float = Field(30.0, gt=0)
    max_retries: int = Field(2, ge=0)
    retry_backoff_s: float = Field(1.0, ge=0)
    json_mode: bool = True
    default_confidence: float = Field(0.8, ge=0, le=1)
    max_input_chars: int = Field(2000, gt=0)

    @model_validator(mode="after")
    def _provider_exists(self) -> "LLMConfig":
        if self.providers and self.provider not in self.providers:
            raise ValueError(f"Unknown LLM provider '{self.provider}'; "
                             f"available: {sorted(self.providers)}")
        return self

    @property
    def active(self) -> ProviderConfig:
        if self.provider not in self.providers:
            raise ValueError(f"No config for LLM provider '{self.provider}'")
        return self.providers[self.provider]


class RouterConfig(BaseModel):
    regex_accept_ambiguous: bool = False
    ml_min_confidence: float = Field(0.75, ge=0, le=1)
    ml_max_entropy: float = Field(0.60, ge=0, le=1)
    ml_min_margin: float = Field(0.15, ge=0, le=1)
    complex_max_chars: int = Field(800, gt=0)
    complex_max_lines: int = Field(6, gt=0)
    use_llm: bool = True
    max_llm_calls: int | None = Field(None, ge=0)
    max_llm_cost_usd: float | None = Field(None, ge=0)


class ApiConfig(BaseModel):
    max_batch_size: int = Field(1000, gt=0)
    use_llm: bool = False
    log_path: str = "logs/classifications.jsonl"
    log_text: bool = False


class AppConfig(BaseModel):
    labels: list[str] = Field(min_length=2)
    preprocessing: PreprocessingConfig = PreprocessingConfig()
    regex: RegexConfig = RegexConfig()
    ml: MLConfig = MLConfig()
    llm: LLMConfig = LLMConfig()
    router: RouterConfig = RouterConfig()
    api: ApiConfig = ApiConfig()

    @model_validator(mode="after")
    def _rules_use_known_labels(self) -> "AppConfig":
        unknown = {r.label for r in self.regex.rules} - set(self.labels)
        if unknown:
            raise ValueError(f"Regex rules reference unknown labels: {sorted(unknown)}")
        return self


def load_config(path: str | os.PathLike | None = None) -> AppConfig:
    """Load config from `path`, $HYBRID_CLF_CONFIG, or the default location."""
    p = Path(path or os.environ.get(CONFIG_ENV_VAR, DEFAULT_CONFIG_PATH))
    if not p.is_file():
        raise FileNotFoundError(f"Config file not found: {p}")
    with p.open(encoding="utf-8") as f:
        return AppConfig.model_validate(yaml.safe_load(f))
