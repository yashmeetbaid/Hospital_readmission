import matplotlib
matplotlib.use("Agg")

import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import numpy as np
import pandas as pd
import streamlit as st

from app.theme import COLORS


# ── Dark Theme ──────────────────────────────────────────────────────

def apply_dark_theme(fig, ax_list=None):
    fig.patch.set_facecolor(COLORS["bg_card"])
    axes = ax_list or fig.get_axes()

    for ax in axes:
        ax.set_facecolor(COLORS["bg_elevated"])
        ax.tick_params(colors=COLORS["text_secondary"], labelsize=8)
        ax.xaxis.label.set_color(COLORS["text_secondary"])
        ax.yaxis.label.set_color(COLORS["text_secondary"])

        if ax.get_title():
            ax.title.set_color(COLORS["text_primary"])
            ax.title.set_fontsize(11)

        for spine in ax.spines.values():
            spine.set_edgecolor(COLORS["border"])

        ax.grid(color=COLORS["border"], linewidth=0.5, alpha=0.6)

    fig.tight_layout(pad=1.5)
    return fig


def show_figure(fig):
    apply_dark_theme(fig)
    #st.pyplot(fig, width="stretch")  # ✅ FIXED
    st.pyplot(fig, use_container_width=True)
    plt.close(fig)


# ── Risk Gauge ──────────────────────────────────────────────────────

def risk_gauge(probability: float, label: str):
    color_map = {
        "High Risk": COLORS["risk_high"],
        "Moderate Risk": COLORS["risk_moderate"],
        "Low Risk": COLORS["risk_low"],
    }

    bar_color = color_map.get(label, COLORS["accent_amber"])

    fig, ax = plt.subplots(figsize=(5, 2.8), subplot_kw={"aspect": "equal"})
    fig.patch.set_facecolor(COLORS["bg_card"])
    ax.set_facecolor(COLORS["bg_card"])

    # Background arc
    theta = np.linspace(np.pi, 0, 200)
    ax.plot(np.cos(theta), np.sin(theta),
            color=COLORS["border"], linewidth=14, solid_capstyle="round")

    # Filled arc
    fill_theta = np.linspace(np.pi, np.pi - (probability * np.pi), 200)
    ax.plot(np.cos(fill_theta), np.sin(fill_theta),
            color=bar_color, linewidth=14, solid_capstyle="round", alpha=0.9)

    # Main value
    ax.text(
        0, -0.15,
        f"{probability:.1%}",
        ha="center",
        va="center",
        fontsize=24,
        fontweight="bold",
        color=COLORS["text_primary"],
        fontfamily="monospace"  # ✅ safer
    )

    # Label (fixed)
    spaced_label = " ".join(label.upper())  # optional spacing effect

    ax.text(
        0, -0.42,
        spaced_label,
        ha="center",
        va="center",
        fontsize=8,
        color=bar_color,
        fontfamily="monospace",
        fontweight="bold"
    )

    ax.set_xlim(-1.3, 1.3)
    ax.set_ylim(-0.6, 1.2)
    ax.axis("off")

    return fig


# ── ROC / PR ──────────────────────────────────────────────────────

def roc_pr_curves(fpr, tpr, roc_auc, precision, recall, pr_auc, model_name=""):
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10, 4))

    ax1.plot(fpr, tpr, color=COLORS["accent_amber"], linewidth=2, label=f"AUC = {roc_auc:.3f}")
    ax1.plot([0, 1], [0, 1], linestyle="--", color=COLORS["border"])
    ax1.fill_between(fpr, tpr, alpha=0.08, color=COLORS["accent_amber"])
    ax1.set_xlabel("False Positive Rate")
    ax1.set_ylabel("True Positive Rate")
    ax1.set_title(f"ROC Curve — {model_name}")
    ax1.legend()

    ax2.plot(recall, precision, color=COLORS["accent_teal"], linewidth=2, label=f"AUC = {pr_auc:.3f}")
    ax2.fill_between(recall, precision, alpha=0.08, color=COLORS["accent_teal"])
    ax2.set_xlabel("Recall")
    ax2.set_ylabel("Precision")
    ax2.set_title(f"PR Curve — {model_name}")
    ax2.legend()

    return apply_dark_theme(fig)


# ── Feature Importance ─────────────────────────────────────────────
def feature_importance_bar(
    importance_df,
    top_n=15,
    title="Feature Importance"
):
    df = importance_df.head(top_n).sort_values("importance_norm")

    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(figsize=(9, max(4, len(df) * 0.4)))

    colors = [
        COLORS["accent_amber"] if v > df["importance_norm"].median()
        else COLORS["accent_teal"]
        for v in df["importance_norm"]
    ]

    bars = ax.barh(df["feature"], df["importance_norm"], color=colors)

    for bar, val in zip(bars, df["importance_norm"]):
        ax.text(
            bar.get_width() + 0.005,
            bar.get_y() + bar.get_height() / 2,
            f"{val:.3f}",
            va="center",
            fontsize=8,
            color=COLORS["text_secondary"],
            fontfamily="monospace"
        )

    ax.set_xlabel("Normalised Importance", fontsize=9)

    # ✅ FIX: now supports title
    ax.set_title(title, fontsize=11, fontweight="bold")

    return apply_dark_theme(fig)

# ── SHAP ───────────────────────────────────────────────────────────

def shap_local_bar(top_positive, top_negative):
    features, values, colors = [], [], []

    for f in reversed(top_negative[:5]):
        features.append(f"{f['feature']} = {f['feature_value']}")
        values.append(f["shap_value"])
        colors.append(COLORS["accent_teal"])

    for f in top_positive[:5]:
        features.append(f"{f['feature']} = {f['feature_value']}")
        values.append(f["shap_value"])
        colors.append(COLORS["accent_red"])

    fig, ax = plt.subplots(figsize=(9, max(4, len(features) * 0.4)))
    bars = ax.barh(features, values, color=colors)

    for bar, val in zip(bars, values):
        ax.text(
            bar.get_width(),
            bar.get_y() + bar.get_height() / 2,
            f"{val:+.3f}",
            va="center",
            fontsize=8,
            color=COLORS["text_secondary"],
            fontfamily="monospace"
        )

    return apply_dark_theme(fig)
def whatif_delta_chart(presets_df):
    """Bar chart of risk deltas across what-if scenarios."""
    import matplotlib.pyplot as plt

    df = presets_df.copy()

    colors = [
        COLORS["accent_teal"] if v < 0 else COLORS["accent_red"]
        for v in df["risk_delta_raw"]
    ]

    fig, ax = plt.subplots(figsize=(9, 4))

    bars = ax.bar(
        df["Scenario"],
        df["risk_delta_raw"] * 100,
        color=colors,
        edgecolor="none",
        width=0.55
    )

    # Baseline
    ax.axhline(0, color=COLORS["border_bright"], linewidth=1)

    # Labels
    for bar, val in zip(bars, df["risk_delta_raw"] * 100):
        ypos = val + 0.3 if val >= 0 else val - 1.5
        ax.text(
            bar.get_x() + bar.get_width() / 2,
            ypos,
            f"{val:+.1f}pp",
            ha="center",
            fontsize=8,
            color=COLORS["text_secondary"],
            fontfamily="monospace"
        )

    ax.set_ylabel("Risk Change (percentage points)", fontsize=9)
    ax.set_title("Predicted Risk Change by Intervention Scenario", fontsize=11, fontweight="bold")
    ax.set_xticklabels(df["Scenario"], rotation=20, ha="right", fontsize=8.5)

    return apply_dark_theme(fig)
def confusion_matrix_heatmap(cm, model_name=""):
    """Render a styled confusion matrix heatmap."""
    import matplotlib.pyplot as plt
    import seaborn as sns

    fig, ax = plt.subplots(figsize=(4.5, 3.8))

    sns.heatmap(
        cm,
        annot=True,
        fmt="d",
        cmap="YlOrRd",
        ax=ax,
        linewidths=1,
        linecolor=COLORS["bg_card"],
        cbar=False,
        xticklabels=["Not Readmitted", "Readmitted"],
        yticklabels=["Not Readmitted", "Readmitted"],
    )

    ax.set_xlabel("Predicted", fontsize=9)
    ax.set_ylabel("Actual", fontsize=9)
    ax.set_title(f"Confusion Matrix — {model_name}", fontsize=11, fontweight="bold")

    return apply_dark_theme(fig)

def subgroup_metric_bars(
    metrics_df,
    col_name,
    metric="AUC-ROC",
):
    """Horizontal bar chart of a metric across subgroup values."""

    import matplotlib.pyplot as plt

    if metrics_df.empty:
        fig, ax = plt.subplots(figsize=(6, 2))
        ax.text(0.5, 0.5, "No data", ha="center", color=COLORS["text_secondary"])
        ax.axis("off")
        return apply_dark_theme(fig)

    df = metrics_df.sort_values(metric, ascending=True)
    avg = df[metric].mean()

    colors = [
        COLORS["accent_teal"] if v >= avg else COLORS["accent_red"]
        for v in df[metric]
    ]

    fig, ax = plt.subplots(figsize=(8, max(3, len(df) * 0.45)))

    bars = ax.barh(
        df["group_value"].astype(str),
        df[metric],
        color=colors,
        height=0.6,
        edgecolor="none"
    )

    # Average line
    ax.axvline(
        avg,
        color=COLORS["accent_amber"],
        linewidth=1.2,
        linestyle="--",
        label=f"Mean ({avg:.3f})"
    )

    # Labels
    for bar, val in zip(bars, df[metric]):
        ax.text(
            bar.get_width() + 0.003,
            bar.get_y() + bar.get_height() / 2,
            f"{val:.3f}",
            va="center",
            fontsize=8,
            color=COLORS["text_secondary"],
            fontfamily="monospace"
        )

    ax.set_xlabel(metric, fontsize=9)
    ax.set_title(f"{metric} by {col_name.upper()}", fontsize=11, fontweight="bold")
    ax.legend(fontsize=8)

    return apply_dark_theme(fig)