"""Subsystems 2 & 4: Exploratory Data Analysis, Customer Profiling & Strategic Insights.

Executes descriptive statistical profiling, multi-index aggregations,
hourly purchasing behavior analysis, correlation matrices, product turnover
velocity, capital efficiency, and actionable business recommendations.
"""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd


TIER_ORDER = [
    "Budget (<$75)",
    "Mid-Range ($75-$250)",
    "Premium ($250-$600)",
    "Luxury (>$600)",
]


def compute_descriptive_stats(df: pd.DataFrame) -> pd.DataFrame:
    """Compute central tendency, dispersion, and distribution shape metrics."""
    cols = [
        "unit_price",
        "order_quantity",
        "discount_pct",
        "net_revenue",
        "profit",
        "review_score",
        "conversion_rate",
    ]
    available = [c for c in cols if c in df.columns]
    stats = df[available].agg(["count", "mean", "median", "std", "var", "min", "max", "skew"]).T
    stats = stats.round(4)
    stats.index.name = "metric"
    return stats.reset_index()


def compute_category_tier_matrix(df: pd.DataFrame) -> pd.DataFrame:
    """Multi-index aggregation cross-referencing sub_category and pricing_tier."""
    grouped = (
        df.groupby(["sub_category", "pricing_tier"], observed=True)
        .agg(
            orders=("order_id", "count"),
            units_sold=("order_quantity", "sum"),
            net_revenue=("net_revenue", "sum"),
            profit=("profit", "sum"),
            avg_price=("unit_price", "mean"),
            avg_review=("review_score", "mean"),
            avg_conversion_pct=("conversion_rate", lambda s: s.mean() * 100.0),
        )
        .round(2)
        .reset_index()
    )
    grouped["pricing_tier"] = pd.Categorical(
        grouped["pricing_tier"], categories=TIER_ORDER, ordered=True
    )
    return grouped.sort_values(["sub_category", "pricing_tier"]).reset_index(drop=True)


def compute_hourly_profile(df: pd.DataFrame) -> pd.DataFrame:
    """Profile purchasing volume, revenue, and conversion by hour of day."""
    hourly = (
        df.groupby("order_hour")
        .agg(
            orders=("order_id", "count"),
            units_sold=("order_quantity", "sum"),
            net_revenue=("net_revenue", "sum"),
            avg_order_value=("net_revenue", "mean"),
            avg_conversion_pct=("conversion_rate", lambda s: s.mean() * 100.0),
        )
        .round(2)
        .reset_index()
    )
    hourly["share_of_orders_pct"] = (
        hourly["orders"] / hourly["orders"].sum() * 100.0
    ).round(2)
    return hourly


def compute_monthly_timeseries(df: pd.DataFrame) -> pd.DataFrame:
    """Aggregate monthly sales with 3-month rolling average and MoM growth."""
    monthly = (
        df.groupby("order_month")
        .agg(
            orders=("order_id", "count"),
            units_sold=("order_quantity", "sum"),
            net_revenue=("net_revenue", "sum"),
            profit=("profit", "sum"),
            avg_review=("review_score", "mean"),
        )
        .sort_index()
        .reset_index()
    )
    monthly["rolling_3m_revenue"] = (
        monthly["net_revenue"].rolling(window=3, min_periods=1).mean().round(2)
    )
    monthly["mom_growth_pct"] = (
        monthly["net_revenue"].pct_change().fillna(0.0) * 100.0
    ).round(2)
    return monthly


def compute_correlation_matrix(df: pd.DataFrame) -> pd.DataFrame:
    """Compute Pearson correlation matrix across quantitative sales variables."""
    cols = [
        "unit_price",
        "discount_pct",
        "order_quantity",
        "net_revenue",
        "profit",
        "review_score",
        "conversion_rate",
    ]
    available = [c for c in cols if c in df.columns]
    return df[available].corr(method="pearson").round(3)


def compute_category_efficiency(df: pd.DataFrame) -> pd.DataFrame:
    """Calculate product turnover velocity and capital efficiency per category."""
    cat = (
        df.groupby("sub_category")
        .agg(
            orders=("order_id", "count"),
            units_sold=("order_quantity", "sum"),
            net_revenue=("net_revenue", "sum"),
            profit=("profit", "sum"),
            avg_price=("unit_price", "mean"),
            avg_cost=("unit_cost", "mean"),
            avg_review=("review_score", "mean"),
            avg_conversion_pct=("conversion_rate", lambda s: s.mean() * 100.0),
            avg_stock=("stock_on_hand", "mean"),
        )
        .reset_index()
    )
    cat["profit_margin_pct"] = np.where(
        cat["net_revenue"] > 0,
        (cat["profit"] / cat["net_revenue"] * 100.0),
        0.0,
    )
    # Turnover velocity: total units sold relative to average standing inventory
    cat["turnover_velocity"] = np.where(
        cat["avg_stock"] > 0, cat["units_sold"] / cat["avg_stock"], 0.0
    )
    # Capital efficiency: profit generated per dollar of average inventory cost
    inv_capital = cat["avg_stock"] * cat["avg_cost"]
    cat["capital_efficiency_ratio"] = np.where(
        inv_capital > 0, cat["profit"] / inv_capital, 0.0
    )
    cat["revenue_share_pct"] = cat["net_revenue"] / cat["net_revenue"].sum() * 100.0

    numeric_cols = cat.select_dtypes(include=[np.number]).columns
    cat[numeric_cols] = cat[numeric_cols].round(2)
    return cat.sort_values("net_revenue", ascending=False).reset_index(drop=True)


def generate_strategic_insights(df: pd.DataFrame) -> dict[str, Any]:
    """Synthesize KPIs and actionable business recommendations from clean data."""
    cat_eff = compute_category_efficiency(df)
    hourly = compute_hourly_profile(df)
    monthly = compute_monthly_timeseries(df)
    corr = compute_correlation_matrix(df)

    top_rev_cat = cat_eff.iloc[0]
    top_eff_cat = cat_eff.sort_values("capital_efficiency_ratio", ascending=False).iloc[0]
    low_eff_cat = cat_eff.sort_values("capital_efficiency_ratio", ascending=True).iloc[0]

    peak_hours = hourly.sort_values("orders", ascending=False).head(3)["order_hour"].tolist()
    peak_hours_fmt = ", ".join(f"{h:02d}:00" for h in sorted(peak_hours))

    q4_months = monthly[monthly["order_month"].str.endswith(("-11", "-12"))]
    non_q4_months = monthly[~monthly["order_month"].str.endswith(("-11", "-12"))]
    q4_lift_pct = 0.0
    if not q4_months.empty and not non_q4_months.empty:
        q4_avg = q4_months["net_revenue"].mean()
        non_q4_avg = non_q4_months["net_revenue"].mean()
        if non_q4_avg > 0:
            q4_lift_pct = round((q4_avg - non_q4_avg) / non_q4_avg * 100.0, 1)

    price_conv_corr = float(corr.loc["unit_price", "conversion_rate"]) if "unit_price" in corr.index else 0.0
    price_rev_corr = float(corr.loc["unit_price", "review_score"]) if "unit_price" in corr.index else 0.0

    recommendations = [
        {
            "pillar": "Inventory Management",
            "priority": "High",
            "finding": (
                f"{top_eff_cat['sub_category']} leads capital efficiency "
                f"({top_eff_cat['capital_efficiency_ratio']:.2f}x return on inventory) "
                f"with a turnover velocity of {top_eff_cat['turnover_velocity']:.2f}x."
            ),
            "action": (
                f"Increase safety stock for {top_eff_cat['sub_category']} ahead of Q4 (+{q4_lift_pct}% seasonal lift) "
                f"while trimming overstock in {low_eff_cat['sub_category']} "
                f"({low_eff_cat['capital_efficiency_ratio']:.2f}x efficiency)."
            ),
        },
        {
            "pillar": "Targeted Marketing Allocation",
            "priority": "High",
            "finding": (
                f"Customer order volume peaks sharply at {peak_hours_fmt}, "
                f"with {top_rev_cat['sub_category']} driving {top_rev_cat['revenue_share_pct']:.1f}% of net revenue."
            ),
            "action": (
                f"Concentrate sponsored product bids and flash-deal push notifications during {peak_hours_fmt} "
                f"to maximize conversion efficiency."
            ),
        },
        {
            "pillar": "Strategic Pricing Adjustments",
            "priority": "Medium",
            "finding": (
                f"Unit price correlates negatively with conversion rate (r = {price_conv_corr:.3f}) "
                f"and mildly with review scores (r = {price_rev_corr:.3f})."
            ),
            "action": (
                "Introduce tiered bundle discounts (10%–15%) on Premium & Luxury SKUs to offset price-elasticity "
                "friction without eroding high-margin Mid-Range segments."
            ),
        },
    ]

    kpis = {
        "total_orders": int(len(df)),
        "total_units_sold": int(df["order_quantity"].sum()),
        "total_net_revenue": round(float(df["net_revenue"].sum()), 2),
        "total_profit": round(float(df["profit"].sum()), 2),
        "overall_margin_pct": round(
            float(df["profit"].sum() / df["net_revenue"].sum() * 100.0)
            if df["net_revenue"].sum() > 0 else 0.0,
            2,
        ),
        "avg_order_value": round(float(df["net_revenue"].mean()), 2),
        "avg_review_score": round(float(df["review_score"].mean()), 2),
        "avg_conversion_pct": round(float(df["conversion_rate"].mean() * 100.0), 2),
        "q4_revenue_lift_pct": q4_lift_pct,
        "peak_hours": peak_hours_fmt,
        "top_revenue_category": str(top_rev_cat["sub_category"]),
        "top_efficiency_category": str(top_eff_cat["sub_category"]),
    }

    return {
        "kpis": kpis,
        "recommendations": recommendations,
    }


def compute_customer_rfm(df: pd.DataFrame) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Compute customer repeat-buyer & RFM (Recency, Frequency, Monetary) segments."""
    if "customer_id" not in df.columns or df.empty:
        empty_df = pd.DataFrame(columns=["segment", "customers", "share_pct", "avg_spend", "total_revenue"])
        return empty_df, {"unique_customers": 0, "repeat_buyer_rate_pct": 0.0, "avg_customer_ltv": 0.0}

    max_ts = df["order_timestamp"].max()
    cust = (
        df.groupby("customer_id")
        .agg(
            last_order=("order_timestamp", "max"),
            frequency=("order_id", "count"),
            monetary=("net_revenue", "sum"),
        )
        .reset_index()
    )
    cust["recency_days"] = (max_ts - cust["last_order"]).dt.days

    repeat_mask = cust["frequency"] >= 2
    median_repeat_spend = float(cust.loc[repeat_mask, "monetary"].median()) if repeat_mask.any() else 0.0

    def _assign_segment(row: pd.Series) -> str:
        if row["frequency"] == 1:
            return "One-Time Buyer"
        if row["frequency"] >= 3 and row["monetary"] >= median_repeat_spend:
            return "Champions"
        if row["recency_days"] <= 180:
            return "Loyal Repeat"
        return "At-Risk Repeat"

    cust["segment"] = cust.apply(_assign_segment, axis=1)

    summary = (
        cust.groupby("segment")
        .agg(
            customers=("customer_id", "count"),
            avg_orders=("frequency", "mean"),
            avg_spend=("monetary", "mean"),
            total_revenue=("monetary", "sum"),
        )
        .reset_index()
    )
    total_cust = len(cust)
    summary["share_pct"] = (summary["customers"] / total_cust * 100.0).round(2)
    summary[["avg_orders", "avg_spend", "total_revenue"]] = summary[
        ["avg_orders", "avg_spend", "total_revenue"]
    ].round(2)
    summary = summary.sort_values("total_revenue", ascending=False).reset_index(drop=True)

    rfm_kpis = {
        "unique_customers": int(total_cust),
        "repeat_buyer_rate_pct": round(float(repeat_mask.sum() / total_cust * 100.0), 2),
        "avg_customer_ltv": round(float(cust["monetary"].mean()), 2),
    }
    return summary, rfm_kpis


def simulate_pricing_impact(
    df: pd.DataFrame,
    target_tier: str = "All Tiers",
    proposed_discount_pct: float = 12.0,
    elasticity: float = 1.35,
) -> dict[str, float]:
    """Estimate revenue, unit volume, and profit impact of a pricing/discount change."""
    subset = df if target_tier == "All Tiers" else df[df["pricing_tier"] == target_tier]
    if subset.empty:
        return {
            "base_revenue": 0.0,
            "projected_revenue": 0.0,
            "revenue_delta": 0.0,
            "base_profit": 0.0,
            "projected_profit": 0.0,
            "profit_delta": 0.0,
            "base_units": 0.0,
            "projected_units": 0.0,
            "projected_conv_pct": 0.0,
        }

    base_units = float(subset["order_quantity"].sum())
    base_rev = float(subset["net_revenue"].sum())
    base_cost = float(subset["total_cost"].sum())
    base_profit = float(subset["profit"].sum())
    avg_current_disc = float(subset["discount_pct"].mean())
    base_conv = float(subset["conversion_rate"].mean() * 100.0)

    current_factor = max(1.0 - avg_current_disc / 100.0, 0.25)
    new_factor = max(1.0 - proposed_discount_pct / 100.0, 0.25)
    price_ratio = new_factor / current_factor

    # Demand elasticity response
    volume_multiplier = float(np.clip(price_ratio ** (-elasticity), 0.5, 2.5))
    projected_units = base_units * volume_multiplier
    projected_rev = base_rev * price_ratio * volume_multiplier
    projected_cost = base_cost * volume_multiplier
    projected_profit = projected_rev - projected_cost
    projected_conv = min(base_conv * volume_multiplier, 35.0)

    return {
        "base_revenue": round(base_rev, 2),
        "projected_revenue": round(projected_rev, 2),
        "revenue_delta": round(projected_rev - base_rev, 2),
        "base_profit": round(base_profit, 2),
        "projected_profit": round(projected_profit, 2),
        "profit_delta": round(projected_profit - base_profit, 2),
        "base_units": round(base_units, 0),
        "projected_units": round(projected_units, 0),
        "projected_conv_pct": round(projected_conv, 2),
    }
