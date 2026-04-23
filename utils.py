"""
utils.py
Shared utility functions: chart generation, formatting, and helpers.
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import seaborn as sns
from io import BytesIO


# ─── Color palette ────────────────────────────────────────────────
PALETTE = {
    "navy":    "#0B1F3A",
    "accent":  "#2563EB",
    "green":   "#16A34A",
    "red":     "#DC2626",
    "yellow":  "#F59E0B",
    "bg":      "#F8FAFC",
    "surface": "#FFFFFF",
    "gray":    "#64748B",
}

sns.set_theme(style="whitegrid", palette="muted")
plt.rcParams.update({
    "figure.facecolor": PALETTE["bg"],
    "axes.facecolor":   PALETTE["bg"],
    "axes.edgecolor":   "#CBD5E1",
    "axes.labelcolor":  PALETTE["navy"],
    "xtick.color":      PALETTE["gray"],
    "ytick.color":      PALETTE["gray"],
    "text.color":       PALETTE["navy"],
    "grid.color":       "#E2E8F0",
    "grid.linewidth":   0.7,
    "font.family":      "DejaVu Sans",
})


def _buf(fig) -> BytesIO:
    buf = BytesIO()
    fig.savefig(buf, format="png", dpi=130, bbox_inches="tight",
                facecolor=PALETTE["bg"])
    buf.seek(0)
    plt.close(fig)
    return buf


# ─── 1. Price vs Year ─────────────────────────────────────────────

def chart_price_vs_year(df: pd.DataFrame) -> BytesIO:
    avg = df.groupby("year")["selling_price"].mean().reset_index()
    fig, ax = plt.subplots(figsize=(8, 4))
    ax.fill_between(avg["year"], avg["selling_price"],
                    alpha=0.15, color=PALETTE["accent"])
    ax.plot(avg["year"], avg["selling_price"],
            color=PALETTE["accent"], linewidth=2.5, marker="o", markersize=5)
    ax.set_title("Average Selling Price by Year", fontsize=14, fontweight="bold", pad=12)
    ax.set_xlabel("Year")
    ax.set_ylabel("Avg Price (Lakhs ₹)")
    ax.xaxis.set_major_locator(plt.MaxNLocator(integer=True))
    return _buf(fig)


# ─── 2. Fuel Type vs Avg Price ────────────────────────────────────

def chart_fuel_vs_price(df: pd.DataFrame) -> BytesIO:
    avg = df.groupby("fuel")["selling_price"].mean().sort_values(ascending=False)
    colors = [PALETTE["accent"], PALETTE["green"], PALETTE["yellow"]]
    fig, ax = plt.subplots(figsize=(6, 4))
    bars = ax.bar(avg.index, avg.values, color=colors[:len(avg)],
                  edgecolor="white", linewidth=0.8, width=0.5)
    for bar in bars:
        ax.text(bar.get_x() + bar.get_width() / 2,
                bar.get_height() + 0.05,
                f"₹{bar.get_height():.2f}L",
                ha="center", va="bottom", fontsize=10, fontweight="bold")
    ax.set_title("Avg Selling Price by Fuel Type", fontsize=14, fontweight="bold", pad=12)
    ax.set_xlabel("Fuel Type")
    ax.set_ylabel("Avg Price (Lakhs ₹)")
    ax.set_ylim(0, avg.values.max() * 1.2)
    return _buf(fig)


# ─── 3. Actual vs Predicted scatter ──────────────────────────────

def chart_actual_vs_predicted(y_test, y_pred) -> BytesIO:
    y_test = np.array(y_test)
    y_pred = np.array(y_pred)
    fig, ax = plt.subplots(figsize=(6, 6))
    ax.scatter(y_test, y_pred, alpha=0.55, color=PALETTE["accent"],
               edgecolors="white", linewidths=0.4, s=40)
    lims = [min(y_test.min(), y_pred.min()), max(y_test.max(), y_pred.max())]
    ax.plot(lims, lims, "--", color=PALETTE["red"], linewidth=1.5, label="Perfect Prediction")
    ax.set_title("Actual vs Predicted Price", fontsize=14, fontweight="bold", pad=12)
    ax.set_xlabel("Actual Price (Lakhs ₹)")
    ax.set_ylabel("Predicted Price (Lakhs ₹)")
    ax.legend(fontsize=9)
    return _buf(fig)


# ─── 4. Feature Importance bar ───────────────────────────────────

def chart_feature_importance(df_importance: pd.DataFrame) -> BytesIO:
    fig, ax = plt.subplots(figsize=(7, 4.5))
    colors = [PALETTE["accent"] if i == 0 else "#93C5FD"
              for i in range(len(df_importance))]
    ax.barh(df_importance["Feature"][::-1],
            df_importance["Importance"][::-1],
            color=colors[::-1], edgecolor="white", height=0.6)
    ax.set_title("Feature Importance (Random Forest)", fontsize=14,
                 fontweight="bold", pad=12)
    ax.set_xlabel("Importance Score")
    for i, (val, feat) in enumerate(zip(df_importance["Importance"][::-1],
                                        df_importance["Feature"][::-1])):
        ax.text(val + 0.002, i, f"{val:.3f}", va="center", fontsize=9)
    return _buf(fig)


# ─── 5. KM Driven Distribution ───────────────────────────────────

def chart_km_distribution(df: pd.DataFrame) -> BytesIO:
    fig, ax = plt.subplots(figsize=(7, 4))
    sns.histplot(df["km_driven"], bins=30, color=PALETTE["accent"],
                 edgecolor="white", ax=ax, kde=True,
                 line_kws={"color": PALETTE["navy"], "lw": 2})
    ax.set_title("KM Driven Distribution", fontsize=14, fontweight="bold", pad=12)
    ax.set_xlabel("KM Driven")
    ax.set_ylabel("Count")
    return _buf(fig)


# ─── 6. Model Comparison bar ─────────────────────────────────────

def chart_model_comparison(metrics_list: list) -> BytesIO:
    names = [m["name"] for m in metrics_list]
    r2s   = [m["R2"]   for m in metrics_list]
    maes  = [m["MAE"]  for m in metrics_list]

    x = np.arange(len(names))
    width = 0.35
    fig, ax = plt.subplots(figsize=(7, 4))
    b1 = ax.bar(x - width / 2, r2s,  width, label="R² Score",
                color=PALETTE["accent"], edgecolor="white")
    b2 = ax.bar(x + width / 2, maes, width, label="MAE",
                color=PALETTE["green"], edgecolor="white")
    ax.set_title("Model Comparison: R² & MAE", fontsize=14, fontweight="bold", pad=12)
    ax.set_xticks(x)
    ax.set_xticklabels(names)
    ax.legend(fontsize=9)
    for bar in list(b1) + list(b2):
        ax.text(bar.get_x() + bar.get_width() / 2,
                bar.get_height() + 0.01,
                f"{bar.get_height():.3f}",
                ha="center", fontsize=8)
    return _buf(fig)


# ─── Formatting helpers ───────────────────────────────────────────

def fmt_price(value: float) -> str:
    """Format a price in lakhs: ₹5.42 Lakhs"""
    return f"₹{value:.2f} Lakhs"


def deal_badge_html(deal: dict) -> str:
    """Return an HTML badge string for Streamlit markdown."""
    return (
        f'<span style="background:{deal["color"]};color:white;'
        f'padding:6px 14px;border-radius:20px;font-weight:700;font-size:1rem;">'
        f'{deal["label"]}</span>'
    )
