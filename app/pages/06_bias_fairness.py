"""
06_bias_fairness.py
-------------------
Bias & Fairness page: subgroup performance analysis across race,
gender, and age with LLM-generated fairness commentary.
"""

import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import numpy as np
import streamlit as st

st.set_page_config(page_title="Bias & Fairness", page_icon="⚖️", layout="wide")

from app.main import load_pipeline
from app.theme import inject_css, page_header, section_label, agent_output_box, COLORS
from app.components.sidebar import render_sidebar
from app.components.charts  import show_figure, subgroup_metric_bars

inject_css()
load_pipeline()

render_sidebar(
    X_test  = st.session_state.get("X_test"),
    y_test  = st.session_state.get("y_test"),
    models  = st.session_state.get("models", {}),
    page_id="bias_fairness"

)

page_header("Bias & Fairness", "Subgroup performance analysis and fairness disparity assessment", "⚖️")

models        = st.session_state.get("models", {})
X_test        = st.session_state.get("X_test")
y_test        = st.session_state.get("y_test")
raw_test_df   = st.session_state.get("raw_test_df")
orchestrator  = st.session_state.get("orchestrator")
analysis      = st.session_state.get("analysis_pipeline")

if X_test is None or y_test is None:
    st.warning("⏳ Data not loaded.")
    st.stop()

model_name    = st.session_state.get("active_model_name", "XGBoost")
model         = models.get(model_name)

if model is None:
    st.error("Active model not found.")
    st.stop()

# ── Run Analysis ──────────────────────────────────────────────────────────────
bias_cache_key = f"bias_{model_name}"

col_btn, col_info = st.columns([1, 3])
with col_btn:
    run_bias = st.button("▶ Run Fairness Analysis", use_container_width=True)
with col_info:
    st.markdown(
        f'<span style="font-family:\'IBM Plex Mono\',monospace; font-size:0.75rem; '
        f'color:{COLORS["text_secondary"]};">Analyses performance across race, gender, and age subgroups. '
        f'Minimum group size: 30 patients.</span>',
        unsafe_allow_html=True,
    )

if run_bias or bias_cache_key not in st.session_state:
    with st.spinner("Running subgroup fairness analysis..."):
        try:
            y_proba = model.predict_proba(X_test)
            demo_df = raw_test_df if raw_test_df is not None else X_test

            # Via analysis pipeline
            fairness_report = analysis.fairness_analysis(
                y_test=y_test,
                y_proba=y_proba,
                demo_df=demo_df,
            )
            # Also run BiasAgent for LLM commentary
            if st.session_state.get("run_llm"):
                bias_result = orchestrator.bias_analysis(
                    X_test=X_test, y_test=y_test,
                    y_proba=y_proba, raw_df=demo_df,
                )
                fairness_report["llm_commentary"] = bias_result.output if bias_result.success else ""
                fairness_report["bias_metadata"]  = bias_result.metadata

            st.session_state[bias_cache_key] = fairness_report

        except Exception as e:
            st.error(f"Fairness analysis failed: {e}")
            st.stop()

report = st.session_state.get(bias_cache_key)
if not report:
    st.info("Press **▶ Run Fairness Analysis** to start.")
    st.stop()

subgroup_metrics = report.get("subgroup_metrics", {})
overall_metrics  = report.get("overall_metrics", {})
disparity_summary= report.get("disparity_summary", {})

# ── Overall KPIs ──────────────────────────────────────────────────────────────
section_label("Overall Model Performance")
c1, c2, c3, c4 = st.columns(4)
with c1: st.metric("AUC-ROC",   f"{overall_metrics.get('AUC-ROC', 0):.4f}")
with c2: st.metric("F1 Score",  f"{overall_metrics.get('F1', 0):.4f}")
with c3: st.metric("Recall",    f"{overall_metrics.get('Recall', 0):.4f}")
with c4: st.metric("Specificity",f"{overall_metrics.get('Specificity', 0):.4f}")

# ── Subgroup Tabs ─────────────────────────────────────────────────────────────
st.markdown("<hr>", unsafe_allow_html=True)
if not subgroup_metrics:
    st.warning("No subgroup metrics available. Check that demographic columns (race, gender, age) exist in the dataset.")
    st.stop()

tabs = st.tabs([col.upper() for col in subgroup_metrics.keys()])

for tab, (col_name, metrics_df) in zip(tabs, subgroup_metrics.items()):
    with tab:
        disp = disparity_summary.get(col_name, {})
        concern   = disp.get("fairness_concern", "—")
        auc_gap   = disp.get("auc_gap", 0)
        worst_grp = disp.get("worst_group", "—")
        worst_auc = disp.get("worst_auc", 0)

        # Concern badge
        concern_color = {
            "High":   COLORS["risk_high"],
            "Medium": COLORS["risk_moderate"],
            "Low":    COLORS["risk_low"],
        }.get(concern, COLORS["text_muted"])

        st.markdown(
            f'<div style="display:flex; gap:2rem; align-items:center; margin-bottom:1rem;">'
            f'<span style="font-family:\'IBM Plex Mono\',monospace; font-size:0.72rem; '
            f'color:{COLORS["text_secondary"]};">Fairness Concern: '
            f'<b style="color:{concern_color};">{concern}</b></span>'
            f'<span style="font-family:\'IBM Plex Mono\',monospace; font-size:0.72rem; '
            f'color:{COLORS["text_secondary"]};">AUC Gap: '
            f'<b style="color:{concern_color};">{auc_gap:.4f}</b></span>'
            f'<span style="font-family:\'IBM Plex Mono\',monospace; font-size:0.72rem; '
            f'color:{COLORS["text_secondary"]};">Worst Group: '
            f'<b style="color:{COLORS["text_primary"]};">{worst_grp} (AUC={worst_auc:.3f})</b></span>'
            f'</div>',
            unsafe_allow_html=True,
        )

        # Metric bars
        metric_choice = st.selectbox(
            "Metric to display",
            ["AUC-ROC", "F1", "Recall", "Precision"],
            key=f"metric_{col_name}",
        )
        fig = subgroup_metric_bars(metrics_df, col_name, metric=metric_choice)
        show_figure(fig)

        # Full metrics table
        with st.expander("📋 Full Subgroup Metrics Table"):
            st.dataframe(metrics_df, use_container_width=True, hide_index=True)

        # PPR analysis
        ppr_df = report.get("ppr_analysis", {}).get(col_name)
        if ppr_df is not None and not ppr_df.empty:
            section_label("Positive Prediction Rate (Demographic Parity)")
            st.dataframe(ppr_df, use_container_width=True, hide_index=True)

        # Equalised odds
        eq_df = report.get("equalised_odds", {}).get(col_name)
        if eq_df is not None and not eq_df.empty:
            section_label("Equalised Odds (TPR / FPR by Group)")
            st.dataframe(eq_df, use_container_width=True, hide_index=True)

# ── LLM Commentary ────────────────────────────────────────────────────────────
llm_text = report.get("llm_commentary", "")
if llm_text:
    st.markdown("<hr>", unsafe_allow_html=True)
    section_label("LLM Fairness Commentary")
    agent_output_box(llm_text)
elif st.session_state.get("run_llm"):
    st.info("LLM commentary not generated. Re-run analysis with LLM enabled.")
