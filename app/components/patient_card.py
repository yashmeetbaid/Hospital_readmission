"""
patient_card.py
---------------
Patient demographics and clinical summary card component.
Renders a structured HTML card with key patient features.
"""

import math
import pandas as pd
import streamlit as st

from app.theme import COLORS, risk_badge


def render_patient_card(
    patient_row: pd.DataFrame,
    prediction:  dict | None = None,
):
    """
    Render a clinical patient summary card.

    Args:
        patient_row: Single-row patient feature DataFrame.
        prediction:  Optional prediction dict (probability, risk_label).
    """
    row = patient_row.iloc[0] if isinstance(patient_row, pd.DataFrame) else patient_row

    def g(k, d="—"):
        v = row.get(k, d)
        if v is None: return d
        if isinstance(v, float) and math.isnan(v): return d
        return v

    # ── Demographics ────────────────────────────────────────
    gender_map = {"1": "Male", "0": "Female", 1: "Male", 0: "Female"}
    gender = gender_map.get(str(g("gender", "—")), str(g("gender", "—")))
    race   = str(g("race", "—")).replace("?", "Unknown")
    age    = g("age", "—")

    # ── Clinical ─────────────────────────────────────────────
    los      = g("time_in_hospital")
    n_meds   = g("num_medications")
    n_labs   = g("num_lab_procedures")
    n_diag   = g("number_diagnoses")
    diag1    = g("diag_group_1", g("diag_1", "—"))
    a1c      = g("A1Cresult", "Not tested")
    insulin  = g("insulin", "—")
    dm_med   = g("diabetesMed", "—")

    # ── Utilisation ───────────────────────────────────────────
    n_inpat  = g("number_inpatient",  0)
    n_emerg  = g("number_emergency",  0)
    n_outpat = g("number_outpatient", 0)

    # ── Risk badge ────────────────────────────────────────────
    risk_html = ""
    if prediction:
        prob  = prediction.get("probability", 0)
        label = prediction.get("risk_label", "Unknown")
        risk_html = f"""
        <div style="display:flex; align-items:center; gap:1rem; margin-bottom:1.25rem;
                    padding-bottom:1rem; border-bottom:1px solid {COLORS['border']};">
            {risk_badge(label)}
            <span style="font-family:'IBM Plex Mono',monospace; font-size:1.4rem;
                          font-weight:600; color:{_risk_color(label)};">
                {prob:.1%}
            </span>
            <span style="font-family:'IBM Plex Mono',monospace; font-size:0.7rem;
                          color:{COLORS['text_muted']}; text-transform:uppercase;
                          letter-spacing:0.08em;">
                30-day readmission probability
            </span>
        </div>"""

    def _row(label: str, value, accent: bool = False):
        val_color = COLORS["accent_amber"] if accent else COLORS["text_primary"]
        return f"""
        <div style="display:flex; justify-content:space-between; align-items:center;
                    padding:0.35rem 0; border-bottom:1px solid {COLORS['bg_elevated']};">
            <span style="font-family:'IBM Plex Mono',monospace; font-size:0.7rem;
                          text-transform:uppercase; letter-spacing:0.07em;
                          color:{COLORS['text_secondary']};">{label}</span>
            <span style="font-family:'IBM Plex Mono',monospace; font-size:0.82rem;
                          font-weight:500; color:{val_color};">{value}</span>
        </div>"""

    def _section(title: str):
        return f"""<div style="font-family:'IBM Plex Mono',monospace; font-size:0.62rem;
                               text-transform:uppercase; letter-spacing:0.12em;
                               color:{COLORS['text_muted']}; margin:1rem 0 0.5rem 0;
                               padding-top:0.75rem; border-top:1px solid {COLORS['border']};">
                       {title}
                   </div>"""

    html = f"""
    <div style="background:{COLORS['bg_card']}; border:1px solid {COLORS['border']};
                border-radius:8px; padding:1.5rem; position:relative; overflow:hidden;">
        <div style="position:absolute; top:0; left:0; right:0; height:2px;
                    background:linear-gradient(90deg,{COLORS['accent_amber']},{COLORS['accent_teal']});"></div>

        {risk_html}

        {_section("Demographics")}
        {_row("Age Group",  age)}
        {_row("Gender",     gender)}
        {_row("Race",       race)}

        {_section("Hospital Stay")}
        {_row("Length of Stay",      f"{los} days",    accent=True)}
        {_row("Medications",         n_meds)}
        {_row("Lab Procedures",      n_labs)}
        {_row("Diagnoses",           n_diag)}
        {_row("Primary Diagnosis",   diag1,            accent=True)}

        {_section("Diabetes Management")}
        {_row("HbA1c Result",        a1c,              accent=(str(a1c) not in ("Not tested", "—", "None")))}
        {_row("Insulin",             insulin)}
        {_row("Diabetes Medication", "Yes" if str(dm_med) in ("1","Yes") else "No")}

        {_section("Prior Utilisation")}
        {_row("Inpatient Visits",    n_inpat,          accent=(float(n_inpat) > 0 if str(n_inpat).replace('.','').isdigit() else False))}
        {_row("Emergency Visits",    n_emerg,          accent=(float(n_emerg) > 0  if str(n_emerg).replace('.','').isdigit()  else False))}
        {_row("Outpatient Visits",   n_outpat)}
    </div>
    """
    st.markdown(html, unsafe_allow_html=True)


def render_similar_patient_card(result: dict, rank: int):
    """
    Render a compact card for a single RAG-retrieved similar patient.

    Args:
        result: Dict from SimilarPatientRetriever.retrieve() results list.
        rank:   Rank number (1 = most similar).
    """
    record = result.get("record", {})
    sim    = result.get("similarity", 0.0)
    outcome= result.get("outcome_text", "Unknown")
    readmitted = result.get("readmitted", None)

    outcome_color = COLORS["accent_red"] if readmitted == 1 else \
                    COLORS["accent_teal"] if readmitted == 0 else \
                    COLORS["text_muted"]

    def g(k, d="—"):
        v = record.get(k, d)
        if v is None: return d
        if isinstance(v, float) and math.isnan(v): return d
        return v

    bar_width = int(sim * 100)
    bar_color = COLORS["accent_teal"] if sim > 0.85 else \
                COLORS["accent_amber"] if sim > 0.70 else \
                COLORS["border_bright"]

    st.markdown(f"""
    <div style="background:{COLORS['bg_elevated']}; border:1px solid {COLORS['border']};
                border-left:3px solid {bar_color}; border-radius:6px;
                padding:1rem 1.2rem; margin-bottom:0.75rem;">
        <div style="display:flex; justify-content:space-between; align-items:center; margin-bottom:0.6rem;">
            <span style="font-family:'IBM Plex Mono',monospace; font-size:0.7rem;
                          text-transform:uppercase; letter-spacing:0.08em;
                          color:{COLORS['text_secondary']};">Similar Patient #{rank}</span>
            <span style="font-family:'IBM Plex Mono',monospace; font-size:0.72rem;
                          color:{outcome_color}; font-weight:600;">{outcome}</span>
        </div>
        <div style="display:flex; gap:2rem; font-family:'IBM Plex Mono',monospace; font-size:0.75rem; color:{COLORS['text_secondary']}; flex-wrap:wrap;">
            <span>Age: <b style="color:{COLORS['text_primary']}">{g('age')}</b></span>
            <span>LOS: <b style="color:{COLORS['text_primary']}">{g('time_in_hospital')} days</b></span>
            <span>Meds: <b style="color:{COLORS['text_primary']}">{g('num_medications')}</b></span>
            <span>Inpatient: <b style="color:{COLORS['text_primary']}">{g('number_inpatient', 0)}</b></span>
            <span>HbA1c: <b style="color:{COLORS['text_primary']}">{g('A1Cresult', 'N/T')}</b></span>
        </div>
        <div style="margin-top:0.65rem; display:flex; align-items:center; gap:0.75rem;">
            <span style="font-family:'IBM Plex Mono',monospace; font-size:0.62rem;
                          text-transform:uppercase; letter-spacing:0.1em;
                          color:{COLORS['text_muted']};">Similarity</span>
            <div style="flex:1; background:{COLORS['border']}; border-radius:4px; height:5px;">
                <div style="width:{bar_width}%; background:{bar_color}; height:5px; border-radius:4px;"></div>
            </div>
            <span style="font-family:'IBM Plex Mono',monospace; font-size:0.72rem;
                          color:{bar_color}; font-weight:600;">{sim:.3f}</span>
        </div>
    </div>
    """, unsafe_allow_html=True)


def _risk_color(label: str) -> str:
    return {
        "High Risk":     COLORS["risk_high"],
        "Moderate Risk": COLORS["risk_moderate"],
        "Low Risk":      COLORS["risk_low"],
    }.get(label, COLORS["accent_amber"])
