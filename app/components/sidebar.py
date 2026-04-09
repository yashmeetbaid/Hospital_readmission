import streamlit as st
import pandas as pd
from app.theme import status_dot, COLORS


def render_sidebar(
    X_test=None,
    y_test=None,
    models=None,
    rag_ready=False,
    llm_ready=False,
    page_id="default"   # ✅ NEW
):
    with st.sidebar:
        st.markdown(
            """<div style="padding:1rem 0 1.5rem 0; border-bottom:1px solid #2D333B; margin-bottom:1.5rem;">
                <div style="font-family:'IBM Plex Mono',monospace; font-size:0.65rem;
                            text-transform:uppercase; letter-spacing:0.15em;
                            color:#484F58; margin-bottom:0.3rem;">Clinical Intelligence Platform</div>
                <div style="font-family:'IBM Plex Mono',monospace; font-size:1.1rem;
                            font-weight:600; color:#E6EDF3; line-height:1.2;">
                    Readmission<br>Risk System</div>
            </div>""",
            unsafe_allow_html=True,
        )

        st.markdown(
            '<div style="font-family:\'IBM Plex Mono\',monospace; font-size:0.65rem; text-transform:uppercase; letter-spacing:0.12em; color:#484F58; margin-bottom:0.75rem;">System Status</div>',
            unsafe_allow_html=True
        )

        def _status_row(label, ok):
            dot = status_dot("green" if ok else "red")
            color = "#2DA44E" if ok else "#DA3633"
            state = "READY" if ok else "OFFLINE"
            st.markdown(
                f'<div style="display:flex; justify-content:space-between; align-items:center; padding:0.3rem 0; font-family:\'IBM Plex Mono\',monospace; font-size:0.72rem;">'
                f'<span style="color:#8B949E;">{dot}{label}</span>'
                f'<span style="color:{color}; font-size:0.65rem;">{state}</span></div>',
                unsafe_allow_html=True,
            )

        _status_row("Model", models is not None and len(models) > 0)
        _status_row("Data", X_test is not None)
        _status_row("RAG", rag_ready)
        _status_row("LLM", llm_ready)

        st.markdown("<hr style='border-color:#2D333B; margin:1.25rem 0;'>", unsafe_allow_html=True)

        # ========================
        # ACTIVE MODEL
        # ========================
        st.markdown(
            '<div style="font-family:\'IBM Plex Mono\',monospace; font-size:0.65rem; text-transform:uppercase; letter-spacing:0.12em; color:#484F58; margin-bottom:0.5rem;">Active Model</div>',
            unsafe_allow_html=True
        )

        model_options = list(models.keys()) if models else ["XGBoost", "Logistic Regression"]

        selected_model = st.selectbox(
            "model",
            model_options,
            label_visibility="collapsed",
            key=f"{page_id}_selected_model_name"   # ✅ FIXED
        )

        if models and selected_model:
            st.session_state["active_model"] = models.get(selected_model)
            st.session_state["active_model_name"] = selected_model

        st.markdown("<hr style='border-color:#2D333B; margin:1.25rem 0;'>", unsafe_allow_html=True)

        # ========================
        # PATIENT SELECTION
        # ========================
        st.markdown(
            '<div style="font-family:\'IBM Plex Mono\',monospace; font-size:0.65rem; text-transform:uppercase; letter-spacing:0.12em; color:#484F58; margin-bottom:0.5rem;">Patient Selection</div>',
            unsafe_allow_html=True
        )

        if X_test is not None and len(X_test) > 0:
            max_idx = min(len(X_test) - 1, 9999)

            patient_idx = st.number_input(
                "Patient Index",
                min_value=0,
                max_value=max_idx,
                value=st.session_state.get("patient_idx", 0),
                step=1,
                key=f"{page_id}_patient_idx_input",   # ✅ FIXED
                label_visibility="collapsed",
            )

            st.session_state["patient_idx"] = int(patient_idx)

            if st.button("Random Patient", use_container_width=True, key=f"{page_id}_random_btn"):
                import random
                st.session_state["patient_idx"] = random.randint(0, max_idx)
                st.rerun()

            if y_test is not None:
                true_label = int(y_test.iloc[int(patient_idx)])
                label_str = "Readmitted" if true_label == 1 else "Not Readmitted"
                label_col = "#CF222E" if true_label == 1 else "#2DA44E"

                st.markdown(
                    f'<div style="font-family:\'IBM Plex Mono\',monospace; font-size:0.7rem; color:{label_col}; margin-top:0.5rem;">TRUE LABEL: {label_str}</div>',
                    unsafe_allow_html=True,
                )

        st.markdown("<hr style='border-color:#2D333B; margin:1.25rem 0;'>", unsafe_allow_html=True)

        # ========================
        # CONTROLS
        # ========================
        st.markdown(
            '<div style="font-family:\'IBM Plex Mono\',monospace; font-size:0.65rem; text-transform:uppercase; letter-spacing:0.12em; color:#484F58; margin-bottom:0.5rem;">Controls</div>',
            unsafe_allow_html=True
        )

        st.checkbox(
            "Enable RAG retrieval",
            key=f"{page_id}_run_rag",
            value=st.session_state.get("run_rag", True)
        )

        st.checkbox(
            "Enable LLM explanations",
            key=f"{page_id}_run_llm",
            value=st.session_state.get("run_llm", False)
        )

        st.markdown("<hr style='border-color:#2D333B; margin:1.25rem 0;'>", unsafe_allow_html=True)

        st.markdown(
            '<div style="font-family:\'IBM Plex Mono\',monospace; font-size:0.62rem; color:#484F58; line-height:1.6; padding-top:0.5rem;">'
            'Decision support only.<br>Not a substitute for clinical<br>judgement.</div>',
            unsafe_allow_html=True,
        )