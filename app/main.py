import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import streamlit as st
import pandas as pd
import numpy as np

'''st.set_page_config(
    page_title="Readmission Risk Intelligence",
    page_icon="🏥",
    layout="wide",
    initial_sidebar_state="expanded",
)'''

from app.theme import inject_css, page_header, section_label, COLORS
from app.components.sidebar import render_sidebar

inject_css()


# ─────────────────────────────────────────────────────────────
# ✅ ROBUST SESSION STATE INITIALIZATION
# ─────────────────────────────────────────────────────────────

def _init_session_state():
    defaults = {
        "pipeline_loaded": False,
        "models": {},
        "X_test": None,
        "y_test": None,
        "X_train": None,
        "y_train": None,
        "raw_test_df": None,
        "patient_idx": 0,
        "active_model": None,
        "active_model_name": "XGBoost",
        "xai_pipeline": None,
        "rag_pipeline": None,
        "analysis_pipeline": None,
        "orchestrator": None,
        "llm_layer": None,
        "evaluation_results": {},
        "run_rag": True,
        "run_llm": False,
        "last_inference": {},
    }

    for k, v in defaults.items():
        if k not in st.session_state:
            st.session_state[k] = v


_init_session_state()


# ─────────────────────────────────────────────────────────────
# ✅ PIPELINE LOADING (CACHED)
# ─────────────────────────────────────────────────────────────

@st.cache_resource(show_spinner=False)
def _load_pipeline():
    ROOT = Path(__file__).resolve().parents[1]
    data_dir = ROOT / "data" / "processed"

    components = {}

    # ── Load Data ─────────────────────────────────
    X_train = pd.read_csv(data_dir / "X_train.csv")
    X_val   = pd.read_csv(data_dir / "X_val.csv")
    X_test  = pd.read_csv(data_dir / "X_test.csv")
    y_train = pd.read_csv(data_dir / "y_train.csv").squeeze()
    y_val   = pd.read_csv(data_dir / "y_val.csv").squeeze()
    y_test  = pd.read_csv(data_dir / "y_test.csv").squeeze()

    components.update({
        "X_train": X_train,
        "X_val": X_val,
        "X_test": X_test,
        "y_train": y_train,
        "y_val": y_val,
        "y_test": y_test,
        "raw_test_df": X_test.copy(),
    })

    # ── Models ────────────────────────────────────
    from src.models.advanced_model import AdvancedModel
    from src.models.baseline_model import BaselineModel

    adv = AdvancedModel()
    adv.fit(X_train, y_train)

    base = BaselineModel()
    base.fit(X_train, y_train)

    components["models"] = {
        "XGBoost": adv,
        "Logistic Regression": base,
    }

    components["active_model"] = adv
    components["active_model_name"] = "XGBoost"

    # ── Evaluation ────────────────────────────────
    from src.models.model_evaluator import ModelEvaluator
    ev = ModelEvaluator()

    components["evaluation_results"] = {
        "advanced": ev.evaluate(y_test, adv.predict_proba(X_test), model_name="XGBoost"),
        "baseline": ev.evaluate(y_test, base.predict_proba(X_test), model_name="LogisticRegression"),
    }

    # ── XAI ───────────────────────────────────────
  

    xai = ExplainabilityPipeline()
    xai.fit(adv.model, X_train)

    #  ADD THIS LINE
    try:
        xai.compute_global_importance(X_train)
    except Exception as e:
        print("SHAP global computation failed:", e)

    components["xai_pipeline"] = xai

    # ── LLM ───────────────────────────────────────
    from src.llm import LLMLayer
    llm = LLMLayer()
    components["llm_layer"] = llm

    # ── RAG ───────────────────────────────────────
    try:
        from src.rag import RAGPipeline
        rag = RAGPipeline()
        rag.load_or_build(X_train)
        components["rag_pipeline"] = rag
    except Exception:
        components["rag_pipeline"] = None

    # ── Orchestrator ──────────────────────────────
    from src.agents import AgentOrchestrator
    orchestrator = AgentOrchestrator(
        rag_pipeline=components.get("rag_pipeline"),
        llm_layer=llm,
    )
    components["orchestrator"] = orchestrator

    # ── Analysis ──────────────────────────────────
    from src.analysis import AnalysisPipeline
    components["analysis_pipeline"] = AnalysisPipeline(model=adv, llm_layer=llm)

    return components


# ─────────────────────────────────────────────────────────────
# ✅ SAFE LOAD WRAPPER
# ─────────────────────────────────────────────────────────────

def load_pipeline():
    if st.session_state.get("pipeline_loaded", False):
        return

    with st.spinner("Loading pipeline..."):
        try:
            components = _load_pipeline()

            for k, v in components.items():
                st.session_state[k] = v

            st.session_state["pipeline_loaded"] = True

        except Exception as e:
            st.error(f"Pipeline failed to load:\n\n{e}")
            st.stop()


# ─────────────────────────────────────────────────────────────
# HELPERS
# ─────────────────────────────────────────────────────────────

def get_active_patient():
    X_test = st.session_state.get("X_test")
    if X_test is None:
        return None
    idx = st.session_state.get("patient_idx", 0)
    return X_test.iloc[[idx]].reset_index(drop=True)


def get_active_model():
    return st.session_state.get("active_model")


# ─────────────────────────────────────────────────────────────
# RUN APP
# ─────────────────────────────────────────────────────────────

load_pipeline()

render_sidebar(
    X_test=st.session_state.get("X_test"),
    y_test=st.session_state.get("y_test"),
    models=st.session_state.get("models", {}),
    rag_ready=st.session_state.get("rag_pipeline") is not None,
    llm_ready=st.session_state.get("llm_layer") is not None,
    page_id="home",   # ✅ IMPORTANT FIX
)

page_header(
    "Hospital Readmission Risk",
    "LLM-Augmented Explainable Clinical Intelligence Platform",
    "🏥"
)


# ─────────────────────────────────────────────────────────────
# METRICS
# ─────────────────────────────────────────────────────────────

eval_results = st.session_state.get("evaluation_results", {})
adv_metrics = eval_results.get("advanced", {})

col1, col2, col3, col4, col5 = st.columns(5)

def safe_metric(val):
    return f"{val:.3f}" if isinstance(val, float) else "—"

with col1:
    st.metric("AUC-ROC", safe_metric(adv_metrics.get("auc_roc")), "XGBoost")
with col2:
    st.metric("F1 Score", safe_metric(adv_metrics.get("f1")))
with col3:
    st.metric("Recall", safe_metric(adv_metrics.get("recall")))
with col4:
    X_test = st.session_state.get("X_test")
    st.metric("Test Patients", f"{len(X_test):,}" if X_test is not None else "—")
with col5:
    rag = st.session_state.get("rag_pipeline")
    st.metric("RAG Index", f"{rag.n_indexed:,}" if rag else "—")


st.markdown("<hr>", unsafe_allow_html=True)


# ─────────────────────────────────────────────────────────────
# PAGES GRID
# ─────────────────────────────────────────────────────────────

section_label("Application Pages")

pages = [
    ("🎯", "01 · Patient Risk", "Real-time prediction with SHAP explanation."),
    ("📊", "02 · Model Performance", "ROC, PR, confusion matrix."),
    ("🔍", "03 · Explainability", "Global + local SHAP."),
    ("🔗", "04 · RAG Insights", "Retrieve similar patients."),
    ("⚗️", "05 · What-If Analysis", "Simulate interventions."),
    ("⚖️", "06 · Bias & Fairness", "Subgroup performance."),
]

cols = st.columns(3)

for i, (icon, title, desc) in enumerate(pages):
    with cols[i % 3]:
        st.markdown(
            f"""
            <div style="background:{COLORS['bg_card']};
                        border:1px solid {COLORS['border']};
                        border-radius:8px;
                        padding:1.25rem;
                        margin-bottom:1rem;
                        height:120px;">
                <div style="font-size:1.4rem;">{icon}</div>
                <div style="font-weight:600; color:{COLORS['text_primary']};">{title}</div>
                <div style="font-size:0.75rem; color:{COLORS['text_secondary']};">{desc}</div>
            </div>
            """,
            unsafe_allow_html=True,
        )


# ─────────────────────────────────────────────────────────────
# STATUS
# ─────────────────────────────────────────────────────────────

if st.session_state.get("pipeline_loaded"):
    st.success("Pipeline loaded successfully")
else:
    st.warning("Pipeline loading...")

if __name__ == "__main__":
    st.set_page_config(
        page_title="Readmission Risk Intelligence",
        page_icon="🏥",
        layout="wide",
        initial_sidebar_state="expanded",
    )    