"""Streamlit dashboard: classify, inspect evaluation reports, monitor usage.
Run: streamlit run dashboard/app.py"""
import json
import os
from pathlib import Path

import pandas as pd
import streamlit as st

from hybrid_clf.config import load_config
from hybrid_clf.evaluation.compare import summary_table
from hybrid_clf.evaluation.metrics import compute_metrics
from hybrid_clf.logging_utils import DecisionLogger
from hybrid_clf.service import build_router, classify_frame

st.set_page_config(page_title="Log classifier", layout="wide")
cfg = load_config(os.environ.get("HYBRID_CLF_CONFIG", "config/default.yaml"))
REPORTS_DIR = Path(os.environ.get("HYBRID_CLF_REPORTS", "reports"))


@st.cache_resource
def get_router(use_llm: bool):
    return build_router(cfg, use_llm=use_llm)


st.title("Hybrid log classifier")
use_llm = st.sidebar.checkbox("Allow LLM calls (costs money)", value=False, key="use_llm")
try:
    router, status = get_router(use_llm)
except (RuntimeError, ValueError, OSError) as e:
    st.error(str(e))
    st.stop()
st.sidebar.write({k: ("on" if v else "off") for k, v in status.items()})
if not status["ml"]:
    st.sidebar.warning("No BERT model found. Run scripts/train_bert.py. Only regex rules are active.")
logger = DecisionLogger(cfg.api.log_path, cfg.api.log_text)

tab_cls, tab_rep, tab_mon = st.tabs(["Classify", "Evaluation reports", "Monitoring"])

with tab_cls:
    text = st.text_area("Log text", key="single_text", height=120)
    if st.button("Classify", key="single_btn"):
        if not text.strip():
            st.warning("Enter some log text.")
        else:
            d = router.classify(text)
            logger.log(d, text)
            c = st.columns(4)
            c[0].metric("Label", d.label or "none")
            c[1].metric("Confidence", f"{d.confidence:.2f}")
            c[2].metric("Route", d.route)
            c[3].metric("Degraded", "yes" if d.degraded else "no")
            st.caption(f"Reason: {d.reason}")
            with st.expander("Engine trace"):
                st.dataframe(pd.DataFrame([{"engine": p.engine, "label": p.label,
                                            "confidence": p.confidence, "latency_ms": p.latency_ms}
                                           for p in d.trace]))
    st.divider()
    up = st.file_uploader("Or classify a CSV file", type="csv", key="batch_file")
    if up is not None:
        df = pd.read_csv(up)
        col = st.selectbox("Text column", list(df.columns),
                           index=list(df.columns).index("text") if "text" in df.columns else 0)
        if len(df) > cfg.api.max_batch_size:
            st.warning(f"Only the first {cfg.api.max_batch_size} rows will be classified.")
        if st.button("Classify file", key="batch_btn"):
            st.session_state["batch_out"] = classify_frame(router, df.head(cfg.api.max_batch_size), col, logger)
    out = st.session_state.get("batch_out")
    if out is not None:
        st.dataframe(out)
        if "label" in out.columns:
            preds = [p if isinstance(p, str) else None for p in out["pred_label"]]  # NaN -> abstained
            m = compute_metrics(out["label"].astype(str).tolist(), preds, cfg.labels)
            a, b, c = st.columns(3)
            a.metric("Accuracy", f"{m['accuracy']:.3f}")
            b.metric("Macro F1", f"{m['macro']['f1']:.3f}")
            c.metric("Coverage", f"{m['coverage']:.3f}")
        st.download_button("Download results CSV", out.to_csv(index=False), "classified.csv", "text/csv")

with tab_rep:
    files = sorted(REPORTS_DIR.glob("eval_*.json"), reverse=True)
    if not files:
        st.info("No reports yet. Run: python scripts\\evaluate.py")
    else:
        sel = st.selectbox("Report", files, format_func=lambda p: p.name, key="report_sel")
        data = json.loads(sel.read_text(encoding="utf-8"))
        meta, res = data["meta"], data["results"]
        if meta.get("dev_data", True):
            st.warning("Development or unknown-provenance data: these are NOT research results.")
        st.caption(f"{meta.get('n_evaluated')} rows, split {meta.get('split')}, "
                   f"hybrid uses LLM: {meta.get('hybrid_uses_llm')}")
        table = summary_table(res)
        st.dataframe(table.style.format(precision=4, na_rep="-"))
        st.bar_chart(table[["accuracy", "macro_f1"]])
        st.bar_chart(table[["mean_latency_ms"]])
        approach = st.selectbox("Confusion matrix for", list(res), key="cm_sel")
        cm = res[approach]["metrics"]["confusion"]
        st.dataframe(pd.DataFrame(cm["matrix"], index=cm["rows_true"], columns=cm["cols_pred"]))

with tab_mon:
    st.subheader("This session")
    st.json(dict(router.stats))
    log_path = Path(cfg.api.log_path)
    st.subheader("Logged classifications")
    if not log_path.is_file():
        st.info("No log file yet.")
    else:
        log = pd.read_json(log_path, lines=True)
        a, b, c = st.columns(3)
        a.metric("Total", len(log))
        b.metric("Degraded", int(log["degraded"].sum()))
        c.metric("Mean engine latency (ms)", f"{log['latency_ms'].mean():.2f}")
        st.bar_chart(log["route"].value_counts())
        st.dataframe(log.tail(50))
