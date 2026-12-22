# Hybrid Intelligent System for Automated Text Classification

Master's-level research project (PFE): a modular Python system that classifies programming logs with three engines and a router that picks the cheapest engine able to answer reliably.

| Engine | Handles | Technology |
|---|---|---|
| 1. Rule-based | Fixed, well-known patterns | Regex |
| 2. Neural ("ml" tier) | Variable patterns | Fine-tuned BERT classifier (Hugging Face Transformers, PyTorch) with temperature-scaled confidence |
| 3. LLM | Ambiguous / complex cases | OpenAI-compatible API; default provider DeepSeek, Qwen and Ollama selectable |

> **Honesty note:** this README claims only what has been built and verified. No real dataset has been used and no research metrics exist yet.

---

## 1. Status

| Step | Component | Status |
|---|---|---|
| 0 | Skeleton, venv, dependencies, `pyproject.toml` | Done |
| 1 | Config (YAML + validation), schemas, preprocessing | Done, tests pass |
| 2 | Regex engine | Done, tests pass |
| 3 | Data loader/splitter, BERT engine (fine-tune, save/load, temperature scaling), `scripts/train_bert.py` | Done, tests pass with a tiny local BERT; **real `bert-base` fine-tuning not yet run** |
| 4 | LLM engine (retries, JSON parsing, token/cost tracking) | Done, **mock-tested only** |
| 5 | Router (Regex -> ML -> LLM, uncertainty, complexity, budget, degraded fallback) | Done, tests pass with stub engines |
| 6 | Evaluation and profiling (metrics, profiler, 4-way comparison, `scripts/evaluate.py`) | Done, tests pass (sandbox); smoke-run on DEV data only |
| 7 | Logging, FastAPI (`/classify`, `/classify/batch`, `/health`, `/metrics`), Streamlit dashboard | Done, tests pass (sandbox); API smoke-tested live with uvicorn |
| - | Logistic Regression baseline | Removed (replaced by BERT) |
| - | Real labeled dataset | **Missing** (blocks any research metric) |

**Verified:** Steps 1-5: 38 tests pass on the author's Windows machine (Python 3.12.4), and the old LogReg `train_ml.py` ran there. After the switch to BERT: 69 tests pass in a Linux sandbox using a tiny randomly initialised BERT (offline); re-run `pytest -v` locally to confirm. No pretrained BERT has been downloaded or fine-tuned yet, so there are no BERT accuracy numbers.

**Not verified:**
- No real LLM API call has been made. Model names and prices in `config/default.yaml` are unverified placeholders; prices default to 0.0, so cost is not tracked until you fill them in.
- No research metrics. Scores on synthetic DEV data (1.00) come from repetitive templates and mean nothing.
- Router thresholds are unvalidated defaults, to be tuned on a validation split of real data.

---

## 2. Architecture

The router calls the BERT engine the **"ml" tier** (route name `ml`, config keys `ml:` and `router.ml_*`). Its confidence is a softmax probability divided by a temperature fitted on a validation split, because raw BERT probabilities tend to be overconfident. Router thresholds therefore refer to calibrated confidence.

```
raw text -> Preprocessor -> Router --+-> RegexEngine   abstains if no match; flags conflicts
                                     +-> MLEngine      probability, entropy, margin
                                     +-> LLMEngine     JSON label, retries, cost tracking
                                     |
                          RoutingDecision(label, confidence, route, reason, degraded, trace)
```

### Router policy (implemented)
1. **Regex** matches one unambiguous label -> accept.
2. Otherwise **ML** (one batched call for all unresolved items): accept if confidence >= `ml_min_confidence`, entropy <= `ml_max_entropy`, margin >= `ml_min_margin` **and** the input is not complex (`complex_max_chars`, `complex_max_lines`, measured on raw text).
3. Otherwise **LLM**, subject to `max_llm_calls` / `max_llm_cost_usd` (per budget window, `Router.reset_budget()`).
4. Budget exhausted or LLM error -> fall back to the ML (else regex) prediction with `degraded=True` and a `reason`. LLM disabled or absent -> same fallback, `degraded=False`.
5. Nothing produced a label -> `route="none"`, `label=None`.

All thresholds live in `config/default.yaml` (`router:` section).

---

## 3. Project structure

```
config/default.yaml            labels, preprocessing, regex rules, ML, LLM providers, router
src/hybrid_clf/
  config.py  schemas.py  preprocessing.py  data.py     [done]
  engines/regex_engine.py  bert_engine.py  llm_engine.py [done]
  router.py                                            [done]
  evaluation/{metrics,profiler,compare}.py             [done]
  logging_utils.py  service.py  api.py                 [done]
dashboard/app.py                                       [done]
scripts/train_bert.py          fine-tune BERT + save model dir + fixed test split + split_meta.json
scripts/evaluate.py            4-way comparison -> reports/eval_<ts>.json + summary CSV
tests/                         test_step1_2.py .. test_step5.py
```

---

## 4. Setup (Windows PowerShell)

```powershell
cd D:\devlepment\PFE
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
pip install -e .
```
The first BERT training downloads the pretrained model from the Hugging Face hub (internet required). To use a GPU, install the CUDA build of PyTorch from pytorch.org.
```powershell
```

## 5. Usage

```powershell
pytest -v
python scripts\train_bert.py                            # DEV synthetic data, NOT research results
python scripts\train_bert.py --data data\raw\logs.csv   # real CSV with columns text,label
python scripts\train_bert.py --model-name distilbert-base-uncased --epochs 2   # lighter option for CPU
python scripts\evaluate.py                              # regex, ml, hybrid (no LLM)
$env:DEEPSEEK_API_KEY = "..."                           # only for real LLM calls
python scripts\evaluate.py --approaches regex,ml,llm,hybrid --use-llm --limit 200
```
Switch provider with `llm.provider` (`deepseek | qwen | ollama`) in the config.

```powershell
uvicorn hybrid_clf.api:create_app --factory --port 8000   # API docs at http://localhost:8000/docs
streamlit run dashboard\app.py                             # dashboard
```
The LLM is off by default in both (`api.use_llm: false`; the dashboard has a checkbox). Raw log text is not written to `logs/classifications.jsonl` unless `api.log_text: true`.

---

## 6. Evaluation (harness implemented; no run on real data yet)

Regex-only, ML-only, LLM-only and Hybrid run on the same saved test split (`data/processed/test.csv`). Abstentions count as errors; reports are flagged `dev_data` automatically for synthetic splits. Metrics:
accuracy, precision, recall, F1, confusion matrix, latency, throughput, CPU, memory, LLM calls, estimated cost, plus the share of inputs resolved by each engine and the accuracy/cost curve over router thresholds.

## 7. Next actions

1. Run `pytest -v` locally.
2. Provide a real dataset (`data/raw/*.csv`, columns `text,label`) and confirm the label set.
3. Set the API key and fill in verified model names and prices.
4. Run `scripts/evaluate.py` on real data (and with `--use-llm` once prices are set).
5. Tune router thresholds on a validation split of real data and report the accuracy/cost trade-off.
6. Run `train_bert.py` on real data (first run downloads the pretrained weights; on a CPU, `bert-base` fine-tuning is slow, so try `distilbert-base-uncased` first or use a GPU).
