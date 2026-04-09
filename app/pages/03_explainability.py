"""
03_explainability.py
--------------------
SHAP Explainability page: global feature importance and local
per-patient explanation with signed contribution bars.
"""

import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import streamlit as st

st.set_page_config(page_title="Explainability", page_icon="🔍", layout="wide")

from app.main import load_pipeline, get_active_patient, get_active_model
from app.theme import inject_css, page_header, section_label, COLORS
from app.components.sidebar import render_sidebar
from app.components.charts  import show_figure, feature_importance_bar, shap_local_bar

inject_css()
load_pipeline()

render_sidebar(
    X_test    = st.session_state.get("X_test"),
    y_test    = st.session_state.get("y_test"),
    models    = st.session_state.get("models", {}),
    rag_ready = st.session_state.get("rag_pipeline") is not None,
    page_id="explainability"

)

page_header("Model Explainability", "Global SHAP importance and local patient-level attribution", "🔍")

xai         = st.session_state.get("xai_pipeline")
patient_row = get_active_patient()
model       = get_active_model()

if xai is None:
    st.warning("⏳ Explainability pipeline not loaded.")
    st.stop()

# ── Tabs ──────────────────────────────────────────────────────────────────────
tab_global, tab_local = st.tabs(["GLOBAL FEATURE IMPORTANCE", "LOCAL PATIENT EXPLANATION"])

# ── Global ────────────────────────────────────────────────────────────────────
with tab_global:
    section_label("Top Features by Mean |SHAP| Value")

    @st.cache_data(show_spinner=False)
    def _global_importance():
        imp = xai.global_importance()
        return imp.importance_df if hasattr(imp, "importance_df") else imp

    with st.spinner("Computing global SHAP values..."):
        try:
            global_imp = _global_importance()
            if global_imp is not None and len(global_imp) > 0:
                top_n = st.slider("Features to display", 5, 30, 15)
                fig = feature_importance_bar(global_imp, top_n=top_n,
                                             title="Global Feature Importance (Mean |SHAP|)")
                show_figure(fig)

                with st.expander("📋 Full Importance Table"):
                    st.dataframe(global_imp.head(30), use_container_width=True, hide_index=True)
            else:
                st.info("No global SHAP data available. Ensure the XAI pipeline was fitted.")
        except Exception as e:
            st.error(f"Global SHAP computation failed: {e}")

    # Group importance
    st.markdown("<hr>", unsafe_allow_html=True)
    section_label("Feature Group Importance")
    try:
        from src.explainability.feature_importance import FeatureImportanceAnalyzer
        analyzer = FeatureImportanceAnalyzer()
        group_df = analyzer.group_importance(global_imp) if global_imp is not None else None
        if group_df is not None and not group_df.empty:
            import matplotlib.pyplot as plt
            fig, ax = plt.subplots(figsize=(8, 3.5))
            colors = [COLORS["accent_amber"], COLORS["accent_teal"], COLORS["accent_blue"],
                      COLORS["risk_moderate"], COLORS["border_bright"],
                      COLORS["risk_high"], COLORS["text_secondary"]]
            ax.barh(group_df["group"], group_df["importance_norm"],
                    color=colors[:len(group_df)], edgecolor="none", height=0.6)
            ax.set_xlabel("Normalised Group Importance")
            ax.set_title("Importance by Clinical Feature Group", fontweight="bold")
            from app.components.charts import apply_dark_theme
            show_figure(apply_dark_theme(fig))
    except Exception:
        pass

# ── Local ─────────────────────────────────────────────────────────────────────
with tab_local:
    if patient_row is None:
        st.info("Select a patient in the sidebar.")
        st.stop()

    idx = st.session_state.get("patient_idx", 0)
    section_label(f"Local SHAP Explanation — Patient #{idx}")

    with st.spinner("Computing local SHAP values..."):
        try:
            local_exp = xai.explain_patient(patient_row)
            top_pos   = local_exp.get("top_positive", [])
            top_neg   = local_exp.get("top_negative", [])

            # Signed bar chart
            fig = shap_local_bar(top_pos, top_neg)
            show_figure(fig)

            # Factor tables
            col_pos, col_neg = st.columns(2)
            with col_pos:
                section_label("Risk-Increasing Factors")
                import pandas as pd
                if top_pos:
                    df = pd.DataFrame(top_pos)[["feature","feature_value","shap_value"]].head(8)
                    df.columns = ["Feature", "Value", "SHAP"]
                    st.dataframe(df, use_container_width=True, hide_index=True)
                else:
                    st.info("No significant risk-increasing factors.")

            with col_neg:
                section_label("Protective Factors")
                if top_neg:
                    df = pd.DataFrame(top_neg)[["feature","feature_value","shap_value"]].head(8)
                    df.columns = ["Feature", "Value", "SHAP"]
                    st.dataframe(df, use_container_width=True, hide_index=True)
                else:
                    st.info("No significant protective factors.")

            # SHAP waterfall via explainability pipeline
            st.markdown("<hr>", unsafe_allow_html=True)
            section_label("SHAP Waterfall Plot")
            try:
                wf_fig = xai.plot_waterfall(patient_row)
                if wf_fig:
                    show_figure(wf_fig)
            except Exception:
                pass

        except Exception as e:
            st.error(f"Local SHAP computation failed: {e}")
