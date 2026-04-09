"""
04_rag_insights.py
------------------
RAG Insights page: similar patient retrieval and LLM-grounded
reasoning from historical clinical cases.
"""

import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import streamlit as st

st.set_page_config(page_title="RAG Insights", page_icon="🔗", layout="wide")

from app.main import load_pipeline, get_active_patient, get_active_model
from app.theme import inject_css, page_header, section_label, agent_output_box, COLORS
from app.components.sidebar      import render_sidebar
from app.components.patient_card import render_similar_patient_card

inject_css()
load_pipeline()

render_sidebar(
    X_test    = st.session_state.get("X_test"),
    y_test    = st.session_state.get("y_test"),
    models    = st.session_state.get("models", {}),
    rag_ready = st.session_state.get("rag_pipeline") is not None,
    page_id="rag_insights"

)

page_header("RAG Insights", "Similar patient retrieval and evidence-grounded clinical reasoning", "🔗")

rag         = st.session_state.get("rag_pipeline")
patient_row = get_active_patient()
model       = get_active_model()
xai         = st.session_state.get("xai_pipeline")
orchestrator= st.session_state.get("orchestrator")

if rag is None:
    st.error(
        "RAG pipeline is not loaded. Ensure the FAISS index has been built. "
        "Run the training pipeline with RAG enabled."
    )
    st.stop()

if patient_row is None:
    st.warning("Select a patient in the sidebar.")
    st.stop()

idx = st.session_state.get("patient_idx", 0)

# ── Controls ──────────────────────────────────────────────────────────────────
ctrl_col1, ctrl_col2, ctrl_col3 = st.columns([1, 1, 3])
with ctrl_col1:
    top_k = st.number_input("Similar patients (K)", 3, 15, 5, key="rag_top_k")
with ctrl_col2:
    run_rag_llm = st.checkbox("LLM reasoning", value=True)
with ctrl_col3:
    run_rag_btn = st.button("🔍 Retrieve Similar Patients", width="content")

rag_cache_key = f"rag_{idx}_{top_k}"

if run_rag_btn or rag_cache_key not in st.session_state:
    with st.spinner("Retrieving similar patients from FAISS index..."):
        try:
            similar_patients = rag.retrieve(patient_row, top_k=int(top_k))
            outcome_stats    = rag.retriever.get_outcome_stats(similar_patients)
            display_df       = rag.retriever.results_to_dataframe(similar_patients)
            st.session_state[rag_cache_key] = {
                "similar_patients": similar_patients,
                "outcome_stats":    outcome_stats,
                "display_df":       display_df,
            }
        except Exception as e:
            st.error(f"Retrieval failed: {e}")
            st.stop()

cached = st.session_state.get(rag_cache_key)
if not cached:
    st.info("Press **🔍 Retrieve Similar Patients** to load results.")
    st.stop()

similar_patients = cached["similar_patients"]
outcome_stats    = cached["outcome_stats"]
display_df       = cached["display_df"]

# ── Outcome Summary KPIs ──────────────────────────────────────────────────────
section_label("Similar Patient Outcome Summary")
k1, k2, k3, k4 = st.columns(4)
with k1: st.metric("Similar Patients Found", outcome_stats.get("n_total", 0))
with k2: st.metric("Were Readmitted",         outcome_stats.get("n_readmitted", 0))
with k3:
    rate = outcome_stats.get("readmission_rate", 0)
    st.metric("Historical Readmission Rate", f"{rate:.1%}")
with k4:
    avg_sim = outcome_stats.get("avg_similarity", 0)
    st.metric("Avg Similarity Score", f"{avg_sim:.3f}")

# ── Patient Cards ─────────────────────────────────────────────────────────────
st.markdown("<hr>", unsafe_allow_html=True)
col_cards, col_table = st.columns([1, 2])

with col_cards:
    section_label(f"Top {len(similar_patients)} Similar Cases")
    for r in similar_patients:
        render_similar_patient_card(r, r["rank"])

with col_table:
    section_label("Comparison Table")
    st.dataframe(display_df, width="stretch", hide_index=True)

    # Readmission rate visual
    n_read = outcome_stats.get("n_readmitted", 0)
    n_tot  = outcome_stats.get("n_total", 1)
    st.markdown(
        f"""<div style="margin-top:1rem;">
        <div class="section-label">Readmission Rate in Similar Cohort</div>
        <div style="background:{COLORS['border']}; border-radius:6px; height:14px; overflow:hidden;">
            <div style="width:{(n_read/n_tot)*100:.1f}%; background:{COLORS['risk_high']};
                         height:14px; border-radius:6px;"></div>
        </div>
        <div style="font-family:'IBM Plex Mono',monospace; font-size:0.72rem;
                     color:{COLORS['text_secondary']}; margin-top:0.4rem;">
            {n_read}/{n_tot} similar patients readmitted ({n_read/n_tot:.1%})
        </div>
        </div>""",
        unsafe_allow_html=True,
    )

# ── LLM Reasoning ─────────────────────────────────────────────────────────────
if run_rag_llm and st.session_state.get("run_llm"):
    st.markdown("<hr>", unsafe_allow_html=True)
    section_label("LLM-Grounded Clinical Reasoning")

    llm_rag_key = f"rag_llm_{idx}_{top_k}"
    if run_rag_btn or llm_rag_key not in st.session_state:
        with st.spinner("Generating evidence-grounded reasoning..."):
            try:
                rag_agent = orchestrator.rag_agent
                prediction = model.predict_single(patient_row)
                shap_exp   = xai.explain_patient(patient_row) if xai else {}
                rag_result = rag_agent.run(
                    patient_row=patient_row,
                    prediction=prediction,
                    shap_explanation=shap_exp,
                    top_k=int(top_k),
                )
                st.session_state[llm_rag_key] = rag_result
            except Exception as e:
                st.error(f"RAG reasoning failed: {e}")

    rag_result = st.session_state.get(llm_rag_key)
    if rag_result and rag_result.success:
        agent_output_box(rag_result.output)
    elif rag_result:
        st.warning(f"Reasoning unavailable: {rag_result.error}")
