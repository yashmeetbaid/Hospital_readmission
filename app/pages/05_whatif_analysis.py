import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import streamlit as st

st.set_page_config(page_title="What-If Analysis", page_icon="⚗️", layout="wide")

# ✅ FIX: import init function
from app.main import load_pipeline, get_active_patient, get_active_model, _init_session_state

from app.theme import inject_css, page_header, section_label, agent_output_box, delta_pill, COLORS
from app.components.sidebar import render_sidebar
from app.components.charts import show_figure, risk_gauge, whatif_delta_chart

# ✅ CRITICAL FIX: initialize session state BEFORE anything
_init_session_state()

inject_css()
load_pipeline()


render_sidebar(
    X_test=st.session_state.get("X_test"),
    y_test=st.session_state.get("y_test"),
    models=st.session_state.get("models", {}),
    page_id="whatif_analysis"
)

page_header(
    "What-If Analysis",
    "Simulate clinical interventions and observe predicted risk changes",
    "⚗️"
)

patient_row = get_active_patient()
model = get_active_model()
xai = st.session_state.get("xai_pipeline")
analysis_pipeline = st.session_state.get("analysis_pipeline")

if patient_row is None or model is None:
    st.warning("⏳ Pipeline not loaded.")
    st.stop()

if analysis_pipeline is None:
    st.error("Analysis pipeline not available.")
    st.stop()

idx = st.session_state.get("patient_idx", 0)

# ── Original Prediction ─────────────────────────────
original_pred = model.predict_single(patient_row)
orig_prob = original_pred.get("probability", 0.0)
orig_label = original_pred.get("risk_label", "Unknown")

section_label(f"Baseline — Patient #{idx}")
base_col, _ = st.columns([1, 2])

with base_col:
    show_figure(risk_gauge(orig_prob, orig_label))

st.markdown("<hr>", unsafe_allow_html=True)

# ── Tabs ───────────────────────────────────────────
tab_preset, tab_custom, tab_sensitivity = st.tabs([
    "PRESET SCENARIOS", "CUSTOM FEATURES", "SENSITIVITY SWEEP"
])

# ── PRESET ─────────────────────────────────────────
with tab_preset:
    section_label("Preset Clinical Intervention Scenarios")

    if st.button("▶ Run All Preset Scenarios"):
        with st.spinner("Simulating..."):
            presets_df = analysis_pipeline.whatif_all_presets(patient_row)
            st.session_state[f"presets_{idx}"] = presets_df

    presets_df = st.session_state.get(f"presets_{idx}")

    if presets_df is not None:
        show_figure(whatif_delta_chart(presets_df))

        section_label("Scenario Comparison Table")
        display_cols = ["Scenario","Description","Original Risk","Modified Risk","Delta","Modified Label"]

        # ✅ FIXED
        st.dataframe(
            presets_df[display_cols],
            width="stretch",
            hide_index=True
        )

        st.markdown("<hr>", unsafe_allow_html=True)
        section_label("Single Scenario Deep-Dive")

        from src.analysis.whatif_analyzer import PRESET_SCENARIOS

        selected = st.selectbox(
            "Select scenario",
            list(PRESET_SCENARIOS.keys())
        )

        if st.button(f"Analyse: {selected}"):
            with st.spinner("Running..."):
                result = analysis_pipeline.whatif_preset(
                    patient_row=patient_row,
                    scenario_name=selected,
                    generate_llm=st.session_state.get("run_llm", True),
                )

                g1, g2 = st.columns(2)

                with g1:
                    section_label("Before")
                    show_figure(risk_gauge(result.original_prob, result.original_risk_label))

                with g2:
                    section_label("After")
                    show_figure(risk_gauge(result.modified_prob, result.modified_risk_label))

                st.markdown(
                    f'<div style="text-align:center;">Risk change: {delta_pill(result.risk_delta)}</div>',
                    unsafe_allow_html=True,
                )

                if result.llm_interpretation:
                    section_label("LLM Interpretation")
                    agent_output_box(result.llm_interpretation)


# ── CUSTOM ─────────────────────────────────────────
with tab_custom:
    section_label("Custom Feature Adjustment")

    row = patient_row.iloc[0]

    def _get(k, d=0):
        try:
            return int(float(row.get(k, d)))
        except:
            return d

    c1, c2, c3 = st.columns(3)

    with c1:
        n_meds = st.slider("Num Medications", 0, 30, _get("num_medications", 10))
        n_inpat = st.slider("Inpatient Visits", 0, 10, _get("number_inpatient", 0))
        n_emerg = st.slider("Emergency Visits", 0, 10, _get("number_emergency", 0))

    with c2:
        los = st.slider("Length of Stay", 1, 14, _get("time_in_hospital", 3))
        n_labs = st.slider("Lab Procedures", 0, 80, _get("num_lab_procedures", 40))

    with c3:
        a1c = st.selectbox("HbA1c", ["None", ">8", ">7", "Norm"])
        insulin = st.selectbox("Insulin", ["No","Down","Steady","Up"])

    if st.button("▶ Compute Modified Risk"):
        changes = {
            "num_medications": n_meds,
            "number_inpatient": n_inpat,
            "number_emergency": n_emerg,
            "time_in_hospital": los,
            "num_lab_procedures": n_labs,
            "A1Cresult": a1c,
            "insulin": insulin,
        }

        with st.spinner("Computing..."):
            result = analysis_pipeline.whatif(
                patient_row=patient_row,
                feature_changes=changes,
                generate_llm=st.session_state.get("run_llm", True),
            )

        g1, g2 = st.columns(2)

        with g1:
            section_label("Original")
            show_figure(risk_gauge(result.original_prob, result.original_risk_label))

        with g2:
            section_label("Modified")
            show_figure(risk_gauge(result.modified_prob, result.modified_risk_label))

        st.markdown(
            f'<div style="text-align:center;">Risk change: {delta_pill(result.risk_delta)}</div>',
            unsafe_allow_html=True,
        )


# ── SENSITIVITY ─────────────────────────────────────
with tab_sensitivity:
    section_label("Sensitivity Sweep")

    feat = st.selectbox("Feature", [
        "num_medications", "time_in_hospital", "num_lab_procedures"
    ])

    vmin = st.number_input("Min", 0, 100, 0)
    vmax = st.number_input("Max", 1, 200, 20)
    steps = st.number_input("Steps", 2, 50, 10)

    if st.button("▶ Run Sensitivity"):
        values = list(range(int(vmin), int(vmax)+1, max(1, (int(vmax)-int(vmin))//int(steps))))

        with st.spinner("Running..."):
            sens_df = analysis_pipeline.sensitivity(patient_row, feat, values)

        import matplotlib.pyplot as plt
        from app.components.charts import apply_dark_theme

        fig, ax = plt.subplots()

        ax.plot(sens_df["feature_value"], sens_df["predicted_prob"] * 100)

        show_figure(apply_dark_theme(fig))

        # ✅ FIXED
        st.dataframe(sens_df, width="stretch", hide_index=True)