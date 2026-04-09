"""
theme.py
--------
Global Streamlit theme: CSS injection, colour tokens, and reusable
styled components for the Hospital Readmission Intelligence Platform.

Aesthetic: Clinical-Industrial — dark slate base, high-contrast
amber/teal accents, monospaced data typography, precise grid layouts.
Functional clarity elevated to something memorable.
"""

import streamlit as st

# ── Colour Tokens ──────────────────────────────────────────────────────────────

COLORS = {
    "bg_primary":     "#0D1117",   # near-black background
    "bg_card":        "#161B22",   # card surfaces
    "bg_elevated":    "#1C2128",   # elevated surfaces
    "border":         "#2D333B",   # subtle borders
    "border_bright":  "#444C56",   # hover borders
    "text_primary":   "#E6EDF3",   # primary text
    "text_secondary": "#8B949E",   # muted text
    "text_muted":     "#484F58",   # very muted
    "accent_amber":   "#D4963A",   # primary accent (warnings, risk)
    "accent_teal":    "#2DA44E",   # success / low risk
    "accent_blue":    "#388BFD",   # info / links
    "accent_red":     "#DA3633",   # high risk / danger
    "risk_high":      "#CF222E",
    "risk_moderate":  "#FB8F44",
    "risk_low":       "#2DA44E",
    "gradient_start": "#1B3A4B",
    "gradient_end":   "#0D1117",
}

# ── Risk Level Palette ─────────────────────────────────────────────────────────

RISK_PALETTE = {
    "High Risk":     {"color": COLORS["risk_high"],     "icon": "🔴", "bg": "#2D0A0A"},
    "Moderate Risk": {"color": COLORS["risk_moderate"],  "icon": "🟠", "bg": "#2D1500"},
    "Low Risk":      {"color": COLORS["risk_low"],       "icon": "🟢", "bg": "#0A2D15"},
}

# ── Global CSS ─────────────────────────────────────────────────────────────────

GLOBAL_CSS = f"""
<style>
@import url('https://fonts.googleapis.com/css2?family=IBM+Plex+Mono:wght@400;500;600&family=IBM+Plex+Sans:wght@300;400;500;600&display=swap');

/* ── Root & Reset ── */
:root {{
    --bg-primary:    {COLORS['bg_primary']};
    --bg-card:       {COLORS['bg_card']};
    --bg-elevated:   {COLORS['bg_elevated']};
    --border:        {COLORS['border']};
    --border-bright: {COLORS['border_bright']};
    --text-primary:  {COLORS['text_primary']};
    --text-secondary:{COLORS['text_secondary']};
    --accent-amber:  {COLORS['accent_amber']};
    --accent-teal:   {COLORS['accent_teal']};
    --accent-blue:   {COLORS['accent_blue']};
    --accent-red:    {COLORS['accent_red']};
    --font-mono:     'IBM Plex Mono', monospace;
    --font-sans:     'IBM Plex Sans', sans-serif;
    --radius:        6px;
    --radius-lg:     12px;
}}

html, body, [class*="css"] {{
    font-family: var(--font-sans) !important;
    color: var(--text-primary) !important;
    background-color: var(--bg-primary) !important;
}}

/* ── Sidebar ── */
[data-testid="stSidebar"] {{
    background-color: {COLORS['bg_card']} !important;
    border-right: 1px solid var(--border) !important;
}}
[data-testid="stSidebar"] .stMarkdown, [data-testid="stSidebar"] label {{
    color: var(--text-secondary) !important;
}}

/* ── Headers ── */
h1 {{ font-family: var(--font-mono) !important; font-size: 1.6rem !important;
     font-weight: 600 !important; letter-spacing: -0.02em !important;
     color: var(--text-primary) !important; margin-bottom: 0.25rem !important; }}
h2 {{ font-family: var(--font-mono) !important; font-size: 1.15rem !important;
     font-weight: 500 !important; color: var(--text-secondary) !important;
     letter-spacing: 0.05em !important; text-transform: uppercase !important; }}
h3 {{ font-family: var(--font-sans) !important; font-size: 1rem !important;
     font-weight: 500 !important; color: var(--text-primary) !important; }}

/* ── Metrics ── */
[data-testid="stMetric"] {{
    background: var(--bg-card);
    border: 1px solid var(--border);
    border-radius: var(--radius);
    padding: 1rem 1.2rem !important;
    transition: border-color 0.2s;
}}
[data-testid="stMetric"]:hover {{ border-color: var(--border-bright); }}
[data-testid="stMetricLabel"] {{
    font-family: var(--font-mono) !important;
    font-size: 0.7rem !important;
    text-transform: uppercase !important;
    letter-spacing: 0.08em !important;
    color: var(--text-secondary) !important;
}}
[data-testid="stMetricValue"] {{
    font-family: var(--font-mono) !important;
    font-size: 1.6rem !important;
    font-weight: 600 !important;
    color: var(--text-primary) !important;
}}
[data-testid="stMetricDelta"] {{
    font-family: var(--font-mono) !important;
    font-size: 0.75rem !important;
}}

/* ── Tabs ── */
[data-testid="stTabs"] button {{
    font-family: var(--font-mono) !important;
    font-size: 0.75rem !important;
    text-transform: uppercase !important;
    letter-spacing: 0.06em !important;
    color: var(--text-secondary) !important;
    border-bottom: 2px solid transparent !important;
    transition: all 0.2s !important;
}}
[data-testid="stTabs"] button[aria-selected="true"] {{
    color: var(--accent-amber) !important;
    border-bottom-color: var(--accent-amber) !important;
}}

/* ── Buttons ── */
.stButton > button {{
    font-family: var(--font-mono) !important;
    font-size: 0.78rem !important;
    font-weight: 500 !important;
    text-transform: uppercase !important;
    letter-spacing: 0.06em !important;
    background: transparent !important;
    border: 1px solid var(--border-bright) !important;
    color: var(--text-primary) !important;
    border-radius: var(--radius) !important;
    transition: all 0.2s !important;
    padding: 0.45rem 1.1rem !important;
}}
.stButton > button:hover {{
    border-color: var(--accent-amber) !important;
    color: var(--accent-amber) !important;
    background: rgba(212,150,58,0.06) !important;
}}

/* ── Selectbox / Inputs ── */
[data-testid="stSelectbox"] > div > div,
[data-testid="stMultiSelect"] > div > div {{
    background: var(--bg-elevated) !important;
    border: 1px solid var(--border) !important;
    border-radius: var(--radius) !important;
    color: var(--text-primary) !important;
    font-family: var(--font-mono) !important;
    font-size: 0.82rem !important;
}}
.stSlider {{ padding: 0.5rem 0 !important; }}

/* ── Dataframes ── */
[data-testid="stDataFrame"] {{
    border: 1px solid var(--border) !important;
    border-radius: var(--radius) !important;
    overflow: hidden !important;
}}
[data-testid="stDataFrame"] th {{
    background: var(--bg-elevated) !important;
    font-family: var(--font-mono) !important;
    font-size: 0.7rem !important;
    text-transform: uppercase !important;
    letter-spacing: 0.06em !important;
    color: var(--text-secondary) !important;
    border-bottom: 1px solid var(--border-bright) !important;
}}
[data-testid="stDataFrame"] td {{
    font-family: var(--font-mono) !important;
    font-size: 0.78rem !important;
    color: var(--text-primary) !important;
}}

/* ── Alerts & Callouts ── */
[data-testid="stAlert"] {{
    border-radius: var(--radius) !important;
    border-left-width: 3px !important;
    font-family: var(--font-sans) !important;
}}

/* ── Divider ── */
hr {{ border-color: var(--border) !important; margin: 1.5rem 0 !important; }}

/* ── Expander ── */
[data-testid="stExpander"] {{
    border: 1px solid var(--border) !important;
    border-radius: var(--radius) !important;
    background: var(--bg-card) !important;
}}
[data-testid="stExpander"] summary {{
    font-family: var(--font-mono) !important;
    font-size: 0.8rem !important;
    text-transform: uppercase !important;
    letter-spacing: 0.06em !important;
    color: var(--text-secondary) !important;
}}

/* ── Spinner ── */
[data-testid="stSpinner"] {{ color: var(--accent-amber) !important; }}

/* ── Progress bar ── */
[data-testid="stProgressBar"] > div > div {{
    background: linear-gradient(90deg, var(--accent-amber), var(--accent-red)) !important;
}}

/* ── Page title strip ── */
.page-header {{
    background: linear-gradient(135deg, {COLORS['bg_card']}, {COLORS['bg_elevated']});
    border: 1px solid var(--border);
    border-radius: var(--radius-lg);
    padding: 1.5rem 2rem;
    margin-bottom: 2rem;
    position: relative;
    overflow: hidden;
}}
.page-header::before {{
    content: "";
    position: absolute;
    top: 0; left: 0; right: 0;
    height: 2px;
    background: linear-gradient(90deg, var(--accent-amber), var(--accent-teal));
}}
.page-header h1 {{ margin: 0 !important; }}
.page-header p {{
    font-family: var(--font-mono);
    font-size: 0.78rem;
    color: var(--text-secondary);
    margin: 0.4rem 0 0 0;
    letter-spacing: 0.04em;
}}

/* ── KPI card ── */
.kpi-card {{
    background: var(--bg-card);
    border: 1px solid var(--border);
    border-radius: var(--radius);
    padding: 1.2rem 1.4rem;
    transition: border-color 0.2s, transform 0.15s;
}}
.kpi-card:hover {{ border-color: var(--border-bright); transform: translateY(-1px); }}
.kpi-label {{
    font-family: var(--font-mono);
    font-size: 0.68rem;
    text-transform: uppercase;
    letter-spacing: 0.1em;
    color: var(--text-secondary);
    margin-bottom: 0.4rem;
}}
.kpi-value {{
    font-family: var(--font-mono);
    font-size: 2rem;
    font-weight: 600;
    line-height: 1;
    color: var(--text-primary);
}}
.kpi-sub {{
    font-family: var(--font-mono);
    font-size: 0.72rem;
    color: var(--text-muted);
    margin-top: 0.35rem;
}}

/* ── Risk badge ── */
.risk-badge {{
    display: inline-block;
    padding: 0.25rem 0.75rem;
    border-radius: 100px;
    font-family: var(--font-mono);
    font-size: 0.72rem;
    font-weight: 600;
    letter-spacing: 0.08em;
    text-transform: uppercase;
}}
.risk-high     {{ background: {COLORS['risk_high']}22; color: {COLORS['risk_high']}; border: 1px solid {COLORS['risk_high']}55; }}
.risk-moderate {{ background: {COLORS['risk_moderate']}22; color: {COLORS['risk_moderate']}; border: 1px solid {COLORS['risk_moderate']}55; }}
.risk-low      {{ background: {COLORS['risk_low']}22; color: {COLORS['risk_low']}; border: 1px solid {COLORS['risk_low']}55; }}

/* ── Agent output box ── */
.agent-output {{
    background: var(--bg-elevated);
    border: 1px solid var(--border);
    border-left: 3px solid var(--accent-amber);
    border-radius: var(--radius);
    padding: 1.25rem 1.5rem;
    font-family: var(--font-sans);
    font-size: 0.88rem;
    line-height: 1.65;
    color: var(--text-primary);
    white-space: pre-wrap;
}}

/* ── Section label ── */
.section-label {{
    font-family: var(--font-mono);
    font-size: 0.65rem;
    text-transform: uppercase;
    letter-spacing: 0.12em;
    color: var(--text-muted);
    margin-bottom: 0.75rem;
    padding-bottom: 0.4rem;
    border-bottom: 1px solid var(--border);
}}

/* ── Status dot ── */
.status-dot {{
    display: inline-block;
    width: 8px; height: 8px;
    border-radius: 50%;
    margin-right: 6px;
}}
.dot-green  {{ background: {COLORS['accent_teal']}; box-shadow: 0 0 6px {COLORS['accent_teal']}80; }}
.dot-amber  {{ background: {COLORS['accent_amber']}; box-shadow: 0 0 6px {COLORS['accent_amber']}80; }}
.dot-red    {{ background: {COLORS['accent_red']}; box-shadow: 0 0 6px {COLORS['accent_red']}80; }}
.dot-grey   {{ background: var(--text-muted); }}

/* ── Delta pill ── */
.delta-down {{ color: {COLORS['accent_teal']}; font-family: var(--font-mono); font-size: 0.82rem; font-weight: 600; }}
.delta-up   {{ color: {COLORS['accent_red']};  font-family: var(--font-mono); font-size: 0.82rem; font-weight: 600; }}
</style>
"""


def inject_css():
    """Inject global CSS into the Streamlit app."""
    st.markdown(GLOBAL_CSS, unsafe_allow_html=True)


def page_header(title: str, subtitle: str = "", icon: str = ""):
    """Render a styled page header strip."""
    icon_html = f'<span style="font-size:1.4rem; margin-right:0.6rem;">{icon}</span>' if icon else ""
    st.markdown(
        f"""<div class="page-header">
            <h1>{icon_html}{title}</h1>
            {"<p>" + subtitle + "</p>" if subtitle else ""}
        </div>""",
        unsafe_allow_html=True,
    )


def section_label(text: str):
    """Render a small uppercase section label."""
    st.markdown(f'<div class="section-label">{text}</div>', unsafe_allow_html=True)


def risk_badge(label: str) -> str:
    """Return HTML for a risk level badge."""
    cls_map = {
        "High Risk":     "risk-high",
        "Moderate Risk": "risk-moderate",
        "Low Risk":      "risk-low",
    }
    cls = cls_map.get(label, "risk-moderate")
    return f'<span class="risk-badge {cls}">{label}</span>'


def agent_output_box(text: str):
    """Render LLM agent output in a styled box."""
    safe = text.replace("<", "&lt;").replace(">", "&gt;")
    st.markdown(f'<div class="agent-output">{safe}</div>', unsafe_allow_html=True)


def status_dot(color: str = "green") -> str:
    """Return HTML for a pulsing status dot. color: green|amber|red|grey"""
    return f'<span class="status-dot dot-{color}"></span>'


def delta_pill(value: float, suffix: str = "") -> str:
    """Return HTML for a coloured delta pill. Negative = green (risk reduction)."""
    cls   = "delta-down" if value < 0 else "delta-up"
    arrow = "↓" if value < 0 else "↑"
    return f'<span class="{cls}">{arrow} {abs(value):.1%}{suffix}</span>'
