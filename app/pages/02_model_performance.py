"""
02_model_performance.py
-----------------------
Model Performance page: ROC/PR curves, confusion matrix, threshold
sensitivity, and side-by-side model comparison.
"""

import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import numpy as np
import streamlit as st

st.set_page_config(page_title="Model Performance", page_icon="📊", layout="wide")

from app.main import load_pipeline
from app.theme import inject_css, page_header, section_label, COLORS
from app.components.sidebar import render_sidebar
from app.components.charts  import show_figure, roc_pr_curves, confusion_matrix_heatmap

inject_css()
load_pipeline()

render_sidebar(
    X_test    = st.session_state.get("X_test"),
    y_test    = st.session_state.get("y_test"),
    models    = st.session_state.get("models", {}),
    rag_ready = st.session_state.get("rag_pipeline") is not None,
    page_id="model_performance"
)

page_header("Model Performance", "ROC/PR curves, confusion matrix, and threshold analysis", "📊")

models = st.session_state.get("models", {})
X_test = st.session_state.get("X_test")
y_test = st.session_state.get("y_test")
eval_r = st.session_state.get("evaluation_results", {})

if X_test is None or y_test is None:
    st.warning("⏳ Data not yet loaded.")
    st.stop()

# ── Model Selector ────────────────────────────────────────────────────────────
model_name = st.selectbox("Select model for analysis", list(models.keys()))
model = models.get(model_name)

if model is None:
    st.error("Model not found.")
    st.stop()

# ── Compute predictions ───────────────────────────────────────────────────────
@st.cache_data(show_spinner=False)
def _compute_curves(model_name: str):
    from sklearn.metrics import roc_curve, precision_recall_curve, auc, confusion_matrix
    m     = st.session_state["models"][model_name]
    proba = m.predict_proba(st.session_state["X_test"])
    pred  = (proba >= 0.5).astype(int)
    yt    = st.session_state["y_test"]

    fpr, tpr, _    = roc_curve(yt, proba)
    roc_auc        = auc(fpr, tpr)
    prec, rec, _   = precision_recall_curve(yt, proba)
    pr_auc         = auc(rec, prec)
    cm             = confusion_matrix(yt, pred)
    return fpr, tpr, roc_auc, prec, rec, pr_auc, cm, proba

fpr, tpr, roc_auc, prec, rec, pr_auc, cm, proba = _compute_curves(model_name)

# ── Summary Metrics ───────────────────────────────────────────────────────────
section_label("Summary Metrics")
from sklearn.metrics import f1_score, precision_score, recall_score, accuracy_score
y_pred = (proba >= 0.5).astype(int)
c1, c2, c3, c4, c5 = st.columns(5)
with c1: st.metric("AUC-ROC",   f"{roc_auc:.4f}")
with c2: st.metric("PR-AUC",    f"{pr_auc:.4f}")
with c3: st.metric("F1 Score",  f"{f1_score(y_test, y_pred, zero_division=0):.4f}")
with c4: st.metric("Recall",    f"{recall_score(y_test, y_pred, zero_division=0):.4f}")
with c5: st.metric("Precision", f"{precision_score(y_test, y_pred, zero_division=0):.4f}")

# ── ROC/PR Curves ─────────────────────────────────────────────────────────────
st.markdown("<hr>", unsafe_allow_html=True)
section_label("ROC & Precision-Recall Curves")
fig = roc_pr_curves(fpr, tpr, roc_auc, prec, rec, pr_auc, model_name)
show_figure(fig)

# ── Confusion Matrix ──────────────────────────────────────────────────────────
st.markdown("<hr>", unsafe_allow_html=True)
cm_col, thresh_col = st.columns([1, 2])

with cm_col:
    section_label("Confusion Matrix (threshold = 0.5)")
    fig = confusion_matrix_heatmap(cm, model_name)
    show_figure(fig)

with thresh_col:
    section_label("Threshold Sensitivity")
    thresholds = np.arange(0.1, 0.95, 0.05)
    rows = []
    for t in thresholds:
        yp = (proba >= t).astype(int)
        from sklearn.metrics import f1_score as _f1, recall_score as _rec, precision_score as _prec
        rows.append({
            "Threshold": round(t, 2),
            "F1":        round(_f1(y_test, yp, zero_division=0), 4),
            "Recall":    round(_rec(y_test, yp, zero_division=0), 4),
            "Precision": round(_prec(y_test, yp, zero_division=0), 4),
            "% Flagged": round(float(yp.mean()), 4),
        })

    import pandas as pd
    thresh_df = pd.DataFrame(rows)
    st.dataframe(thresh_df, use_container_width=True, hide_index=True)

# ── Model Comparison ──────────────────────────────────────────────────────────
if len(models) > 1:
    st.markdown("<hr>", unsafe_allow_html=True)
    section_label("Model Comparison")
    comp_rows = []
    for mn, m in models.items():
        p = m.predict_proba(X_test)
        yp = (p >= 0.5).astype(int)
        from sklearn.metrics import roc_auc_score
        comp_rows.append({
            "Model":     mn,
            "AUC-ROC":   round(roc_auc_score(y_test, p), 4),
            "F1":        round(f1_score(y_test, yp, zero_division=0), 4),
            "Recall":    round(recall_score(y_test, yp, zero_division=0), 4),
            "Precision": round(precision_score(y_test, yp, zero_division=0), 4),
            "Accuracy":  round(accuracy_score(y_test, yp), 4),
        })
    import pandas as pd
    st.dataframe(pd.DataFrame(comp_rows), use_container_width=True, hide_index=True)
