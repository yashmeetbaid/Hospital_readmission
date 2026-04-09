"""
01_patient_risk.py
------------------
Patient Risk Prediction page.

Shows:
  - Risk gauge for the selected patient
  - Patient demographics card
  - LLM-generated clinical explanation
  - Care-coordinator narrative
  - Run inference button
"""

import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import streamlit as st

st.set_page_config(page_title="Patient Risk", page_icon="🎯", layout="wide")

from app.main import load_pipeline, get_active_patient, get_active_model
from app.theme import inject_css, page_header, section_label, agent_output_box, COLORS
from app.components.sidebar      import render_sidebar
from app.components.charts       import show_figure, risk_gauge
from app.components.patient_card import render_patient_card

inject_css()
load_pipeline()

render_sidebar(
    X_test    = st.session_state.get("X_test"),
    y_test    = st.session_state.get("y_test"),
    models    = st.session_state.get("models", {}),
    rag_ready = st.session_state.get("rag_pipeline") is not None,
    llm_ready = (st.session_state.get("llm_layer") or type("L",(),{"is_available":lambda self:False})()).is_available()
                if st.session_state.get("llm_layer") else False,
    page_id   = "patient_risk"            
)

page_header("Patient Risk Prediction", "Real-time readmission risk scoring and clinical explanation", "🎯")

patient_row = get_active_patient()
model       = get_active_model()
orchestrator= st.session_state.get("orchestrator")
xai         = st.session_state.get("xai_pipeline")

if patient_row is None or model is None:
    st.warning("⏳ Pipeline not yet loaded. Please wait for initialization to complete.")
    st.stop()

idx        = st.session_state.get("patient_idx", 0)
model_name = st.session_state.get("active_model_name", "XGBoost")

# ── Run Inference ──────────────────────────────────────────────────────────────
col_btn, col_idx = st.columns([1, 4])
with col_btn:
    run_pressed = st.button("▶ Run Inference", use_container_width=True)

with col_idx:
    st.markdown(
        f'<span style="font-family: IBM Plex Mono, monospace; font-size:0.75rem; '
        f'color:#8B949E;">Patient Index: <b style="color:#E6EDF3;">'
        f'{idx}</b> · Model: <b style="color:#D4963A;">{model_name}</b></span>',
        unsafe_allow_html=True,
    )

# Auto-run on page load if we have a cached result for this patient
cache_key = f"inference_{idx}_{model_name}"
if run_pressed or cache_key not in st.session_state:
    with st.spinner("Running inference pipeline..."):
        result = orchestrator.patient_inference(
            patient_row=patient_row,
            model=model,
            xai_pipeline=xai,
            model_name=model_name,
            run_rag=st.session_state.get("run_rag", True),
            run_narrative=st.session_state.get("run_llm", True),
        )
        st.session_state[cache_key]       = result
        st.session_state["last_inference"]= result

result = st.session_state.get(cache_key) or st.session_state.get("last_inference")
if result is None:
    st.info("Press **▶ Run Inference** to analyse this patient.")
    st.stop()

prediction = result.prediction
prob       = prediction.get("probability", 0.0)
label      = prediction.get("risk_label", "Unknown")

# ── Layout ────────────────────────────────────────────────────────────────────
left_col, right_col = st.columns([1, 2])

with left_col:
    section_label("Risk Score")
    fig = risk_gauge(prob, label)
    show_figure(fig)

    st.markdown("<br>", unsafe_allow_html=True)
    section_label("Patient Summary")
    render_patient_card(patient_row, prediction)

with right_col:
    tabs = st.tabs(["CLINICAL EXPLANATION", "CARE COORDINATOR", "AGENT STATUS"])

    with tabs[0]:
        if result.explanation_result and result.explanation_result.success:
            agent_output_box(result.explanation_result.output)
        elif result.risk_result and result.risk_result.success:
            agent_output_box(result.risk_result.output)
        else:
            st.warning("LLM explanation unavailable — check API key configuration.")
            if result.shap_explanation:
                section_label("Top Risk Factors (SHAP)")
                for f in result.shap_explanation.get("top_positive", [])[:5]:
                    st.markdown(
                        f'<div style="font-family:\'IBM Plex Mono\',monospace; '
                        f'font-size:0.8rem; color:{COLORS["text_primary"]}; padding:0.2rem 0;">'
                        f'↑ {f["feature"]} = {f["feature_value"]}  '
                        f'<span style="color:{COLORS["text_muted"]};">(SHAP: {f["shap_value"]:+.3f})</span></div>',
                        unsafe_allow_html=True,
                    )

    with tabs[1]:
        narrative = (result.explanation_result.metadata or {}).get("narrative", "")
        if narrative:
            agent_output_box(narrative)
        else:
            st.info("Narrative not generated. Enable LLM in sidebar and re-run.")

    with tabs[2]:
        section_label("Agent Execution Summary")
        col_a, col_b = st.columns(2)
        with col_a:
            for agent in result.agents_run:
                st.markdown(
                    f'<div style="font-family:\'IBM Plex Mono\',monospace; font-size:0.75rem; '
                    f'color:{COLORS["accent_teal"]}; padding:0.2rem 0;">✓ {agent}</div>',                
                    unsafe_allow_html=True,
                )
        with col_b:
            for agent in result.agents_failed:
                st.markdown(
                    f'<div style="font-family:\'IBM Plex Mono\',monospace; font-size:0.75rem; '
                    f'color:{COLORS["accent_red"]}; padding:0.2rem 0;">✗ {agent}</div>',                
                    unsafe_allow_html=True,
                )
        st.markdown(
            f'<div style="font-family:\'IBM Plex Mono\',monospace; font-size:0.72rem; '
            f'color:{COLORS["text_muted"]}; margin-top:0.75rem;">'
            f'Elapsed: {result.elapsed_seconds:.2f}s</div>',
            unsafe_allow_html=True,
        )

# ── Handover Summary ──────────────────────────────────────────────────────────
if st.session_state.get("run_llm"):
    st.markdown("<hr>", unsafe_allow_html=True)
    with st.expander("📋 Generate Clinical Handover Summary"):
        if st.button("Generate Handover Note"):
            with st.spinner("Generating handover summary..."):
                summary = orchestrator.generate_handover_summary(
                    patient_row=patient_row,
                    prediction=prediction,
                    shap_explanation=result.shap_explanation,
                    rag_result=result.rag_result,
                    model_name=model_name,
                )
                if summary.success:
                    agent_output_box(summary.output)
                else:
                    st.error("Summary generation failed.")
