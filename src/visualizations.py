"""Subsystem 3: Data Visualization & Trend Dissection (Matplotlib & Seaborn).

Generates publication-grade static charts saved to exports/figures/:
1. Time-Series Line Chart (Monthly Revenue & 3M Rolling Average)
2. Distribution Histogram & KDE Plot (Unit Price Distribution by Tier)
3. Categorical Bar Plot (Net Revenue & Profit Margin by Electronics Sub-Category)
4. Correlation Heatmap (Price, Ratings, Conversion Rate, Quantity, Profit)
"""

from __future__ import annotations

from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns


def _apply_theme() -> None:
    sns.set_theme(style="whitegrid", context="talk")
    plt.rcParams.update({
        "figure.facecolor": "#FFFFFF",
        "axes.facecolor": "#FFFFFF",
        "axes.edgecolor": "#CBD5E1",
        "axes.labelcolor": "#0F172A",
        "text.color": "#0F172A",
        "xtick.color": "#334155",
        "ytick.color": "#334155",
        "grid.color": "#E2E8F0",
        "grid.alpha": 0.7,
        "font.family": "sans-serif",
    })


def generate_all_figures(
    clean_df: pd.DataFrame,
    monthly_df: pd.DataFrame,
    cat_eff_df: pd.DataFrame,
    corr_df: pd.DataFrame,
    output_dir: Path,
) -> dict[str, Path]:
    """Render and save all 4 core Matplotlib/Seaborn figures."""
    output_dir.mkdir(parents=True, exist_ok=True)
    _apply_theme()
    paths: dict[str, Path] = {}

    # 1. Time-Series Line Chart
    fig, ax = plt.subplots(figsize=(12, 5.5))
    x = np.arange(len(monthly_df))
    ax.plot(
        x,
        monthly_df["net_revenue"] / 1000.0,
        marker="o",
        linewidth=2.4,
        color="#38BDF8",
        label="Monthly Net Revenue ($K)",
    )
    ax.plot(
        x,
        monthly_df["rolling_3m_revenue"] / 1000.0,
        linestyle="--",
        linewidth=2.2,
        color="#F59E0B",
        label="3-Month Rolling Avg ($K)",
    )
    ax.fill_between(x, monthly_df["net_revenue"] / 1000.0, alpha=0.14, color="#38BDF8")
    ax.set_xticks(x)
    ax.set_xticklabels(monthly_df["order_month"], rotation=45, ha="right", fontsize=9)
    ax.set_title("Monthly Amazon Electronics Net Revenue & Seasonal Trend", fontsize=14, fontweight="bold", pad=14)
    ax.set_ylabel("Net Revenue ($ Thousands)", fontsize=11)
    ax.legend(facecolor="#FFFFFF", edgecolor="#CBD5E1", fontsize=10)
    fig.tight_layout()
    p1 = output_dir / "01_monthly_timeseries.png"
    fig.savefig(p1, dpi=180)
    plt.close(fig)
    paths["timeseries"] = p1

    # 2. Distribution Histogram & KDE Plot
    fig, ax = plt.subplots(figsize=(11, 5.5))
    sns.histplot(
        data=clean_df,
        x="unit_price",
        bins=45,
        kde=True,
        color="#818CF8",
        edgecolor="#1E293B",
        alpha=0.65,
        ax=ax,
    )
    median_price = clean_df["unit_price"].median()
    mean_price = clean_df["unit_price"].mean()
    ax.axvline(median_price, color="#34D399", linestyle="--", linewidth=2, label=f"Median: ${median_price:,.2f}")
    ax.axvline(mean_price, color="#F472B6", linestyle="-.", linewidth=2, label=f"Mean: ${mean_price:,.2f}")
    ax.set_title("Unit Price Distribution & KDE (Post-IQR Cleansing)", fontsize=14, fontweight="bold", pad=14)
    ax.set_xlabel("Unit Price ($ USD)", fontsize=11)
    ax.set_ylabel("Order Frequency", fontsize=11)
    ax.legend(facecolor="#FFFFFF", edgecolor="#CBD5E1", fontsize=10)
    fig.tight_layout()
    p2 = output_dir / "02_price_distribution_kde.png"
    fig.savefig(p2, dpi=180)
    plt.close(fig)
    paths["distribution"] = p2

    # 3. Categorical Bar Plot
    fig, ax = plt.subplots(figsize=(12, 6))
    ordered = cat_eff_df.sort_values("net_revenue", ascending=True)
    palette = sns.color_palette("viridis", n_colors=len(ordered))
    bars = ax.barh(ordered["sub_category"], ordered["net_revenue"] / 1000.0, color=palette, edgecolor="#0F172A")
    for bar, margin in zip(bars, ordered["profit_margin_pct"]):
        ax.text(
            bar.get_width() + max(ordered["net_revenue"] / 1000.0) * 0.015,
            bar.get_y() + bar.get_height() / 2,
            f"${bar.get_width():,.0f}K ({margin:.1f}% margin)",
            va="center",
            fontsize=9.5,
            color="#0F172A",
        )
    ax.set_xlim(0, max(ordered["net_revenue"] / 1000.0) * 1.28)
    ax.set_title("Net Revenue & Profit Margin by Electronics Sub-Category", fontsize=14, fontweight="bold", pad=14)
    ax.set_xlabel("Net Revenue ($ Thousands)", fontsize=11)
    ax.set_ylabel("")
    fig.tight_layout()
    p3 = output_dir / "03_category_revenue_bars.png"
    fig.savefig(p3, dpi=180)
    plt.close(fig)
    paths["category_bars"] = p3

    # 4. Correlation Heatmap
    fig, ax = plt.subplots(figsize=(9.5, 7.5))
    sns.heatmap(
        corr_df,
        annot=True,
        fmt=".2f",
        cmap="coolwarm",
        center=0,
        linewidths=0.6,
        linecolor="#0F172A",
        square=True,
        cbar_kws={"shrink": 0.8},
        ax=ax,
    )
    ax.set_title("Quantitative Sales & Engagement Correlation Matrix", fontsize=14, fontweight="bold", pad=14)
    plt.xticks(rotation=35, ha="right", fontsize=10)
    plt.yticks(rotation=0, fontsize=10)
    fig.tight_layout()
    p4 = output_dir / "04_correlation_heatmap.png"
    fig.savefig(p4, dpi=180)
    plt.close(fig)
    paths["heatmap"] = p4

    return paths
