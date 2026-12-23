"""Interactive Business Intelligence & EDA Dashboard for Amazon Electronics Sales."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

from src.data_generator import generate_raw_sales_data
from src.eda_insights import (
    TIER_ORDER,
    compute_category_efficiency,
    compute_category_tier_matrix,
    compute_correlation_matrix,
    compute_customer_rfm,
    compute_descriptive_stats,
    compute_hourly_profile,
    compute_monthly_timeseries,
    generate_strategic_insights,
    simulate_pricing_impact,
)
from src.preprocessing import clean_and_preprocess
from src.visualizations import generate_all_figures


PROJECT_ROOT = Path(__file__).resolve().parent

st.set_page_config(
    page_title="Amazon Electronics BI & EDA",
    page_icon="⚡",
    layout="wide",
    initial_sidebar_state="expanded",
)

CUSTOM_CSS = """
<style>
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700;800&family=JetBrains+Mono:wght@500;600&display=swap');

/* Gallery-White Editorial System (HorizonX + Figma Community + Upstream SaaS) */
html, body, [class*="css"] {
    font-family: 'Inter', -apple-system, BlinkMacSystemFont, sans-serif;
}

.stApp {
    background-color: #FFFFFF;
    color: #111111;
}

/* Sidebar: Calm #F7F7F8 surface with 1px hairline border */
[data-testid="stSidebar"] {
    background-color: #F7F7F8;
    border-right: 1px solid rgba(0, 0, 0, 0.08);
}

/* Top Editorial Header */
.editorial-header {
    display: flex;
    flex-wrap: wrap;
    justify-content: space-between;
    align-items: flex-end;
    gap: 1rem;
    padding: 1.25rem 0 1.25rem 0;
    margin-bottom: 1.25rem;
    border-bottom: 1px solid rgba(0, 0, 0, 0.08);
}
.eyebrow-pill {
    display: inline-flex;
    align-items: center;
    gap: 6px;
    background: #F5F5F7;
    border: 1px solid rgba(0, 0, 0, 0.08);
    border-radius: 999px;
    padding: 0.22rem 0.7rem;
    font-size: 0.72rem;
    font-weight: 600;
    letter-spacing: 0.06em;
    text-transform: uppercase;
    color: #555555;
    margin-bottom: 0.55rem;
}
.hero-title {
    font-size: 2.05rem;
    font-weight: 800;
    letter-spacing: -0.03em;
    line-height: 1.1;
    color: #0A0A0A;
    margin: 0 0 0.35rem 0;
}
.hero-subtitle {
    color: #6E6E6E;
    font-size: 0.95rem;
    margin: 0;
}

/* Dual-Capsule Status Pills (HorizonX + Figma Filter Badge) */
.capsule-group {
    display: flex;
    flex-wrap: wrap;
    gap: 0.5rem;
    align-items: center;
}
.capsule-pill {
    display: inline-flex;
    align-items: center;
    gap: 6px;
    background: #F5F5F7;
    border: 1px solid rgba(0, 0, 0, 0.08);
    border-radius: 999px;
    padding: 0.38rem 0.85rem;
    font-size: 0.78rem;
    font-weight: 600;
    color: #111111;
    font-variant-numeric: tabular-nums;
}
.capsule-pill-blue {
    background: rgba(13, 153, 255, 0.08);
    border-color: rgba(13, 153, 255, 0.30);
    color: #0D99FF;
}
.capsule-pill-mint {
    background: #DCFCE7;
    border-color: #BBF7D0;
    color: #166534;
}
.capsule-pill-amber {
    background: #FEF3C7;
    border-color: #FDE68A;
    color: #92400E;
}

/* Flat 1px-Bordered Bento KPI Cards with Tabular Numerals */
.kpi-card {
    background: #FFFFFF;
    border: 1px solid rgba(0, 0, 0, 0.08);
    border-radius: 14px;
    padding: 1.1rem 1.2rem;
    transition: border-color 0.18s ease, transform 0.18s ease;
}
.kpi-card:hover {
    border-color: #111111;
    transform: translateY(-2px);
}
.kpi-label {
    font-size: 0.72rem;
    font-weight: 600;
    text-transform: uppercase;
    letter-spacing: 0.06em;
    color: #737373;
    margin-bottom: 0.45rem;
}
.kpi-value {
    font-size: 1.72rem;
    font-weight: 800;
    letter-spacing: -0.025em;
    color: #0A0A0A;
    font-variant-numeric: tabular-nums;
    line-height: 1.15;
}
.kpi-delta {
    display: inline-block;
    font-size: 0.75rem;
    font-weight: 600;
    margin-top: 0.5rem;
    padding: 0.16rem 0.55rem;
    border-radius: 999px;
    background: #DCFCE7;
    color: #166534;
    font-variant-numeric: tabular-nums;
}
.kpi-delta-amber {
    background: #FEF3C7;
    color: #92400E;
}
.kpi-delta-neutral {
    background: #F5F5F7;
    color: #555555;
}

/* Recommendation Cards (1px hairline + subtle left accent) */
.rec-card {
    background: #FFFFFF;
    border: 1px solid rgba(0, 0, 0, 0.08);
    border-left: 3.5px solid #0D99FF;
    border-radius: 12px;
    padding: 1.1rem 1.25rem;
    margin-bottom: 0.85rem;
}
.rec-card-high {
    border-left-color: #111111;
}
.rec-card-medium {
    border-left-color: #0D99FF;
}
.badge {
    display: inline-block;
    padding: 0.18rem 0.6rem;
    border-radius: 999px;
    font-size: 0.70rem;
    font-weight: 700;
    letter-spacing: 0.05em;
    text-transform: uppercase;
}
.badge-high {
    background: #111111;
    color: #FFFFFF;
}
.badge-medium {
    background: rgba(13, 153, 255, 0.12);
    color: #0D99FF;
}

/* Stark Black Active Pill Tabs (HorizonX / Swiss Minimalism) */
.stTabs [data-baseweb="tab-list"] {
    gap: 6px;
    background-color: #F5F5F7;
    padding: 5px;
    border-radius: 999px;
    border: 1px solid rgba(0, 0, 0, 0.06);
    width: fit-content;
}
.stTabs [data-baseweb="tab"] {
    border-radius: 999px;
    padding: 7px 16px;
    color: #555555;
    font-size: 0.85rem;
    font-weight: 600;
    border: none !important;
}
.stTabs [aria-selected="true"] {
    background-color: #111111 !important;
    color: #FFFFFF !important;
}
.stTabs [data-baseweb="tab-highlight"] {
    display: none;
}

/* Monospace metric pills */
.mono-tag {
    font-family: 'JetBrains Mono', monospace;
    font-size: 0.76rem;
    background: #F5F5F7;
    border: 1px solid rgba(0, 0, 0, 0.08);
    padding: 2px 7px;
    border-radius: 6px;
    color: #111111;
}
</style>
"""
st.markdown(CUSTOM_CSS, unsafe_allow_html=True)

PLOTLY_LAYOUT = dict(
    template="plotly_white",
    paper_bgcolor="#FFFFFF",
    plot_bgcolor="#FFFFFF",
    font=dict(family="Inter, sans-serif", color="#111111"),
    margin=dict(l=20, r=60, t=52, b=20),
)


@st.cache_data(show_spinner=False)
def load_and_process_synthetic(n_rows: int, seed: int, remove_outliers: bool):
    raw_df = generate_raw_sales_data(n_rows=n_rows, seed=seed)
    clean_df, flagged_df, report = clean_and_preprocess(
        raw_df, remove_outliers=remove_outliers
    )
    return raw_df, clean_df, flagged_df, report


@st.cache_data(show_spinner=False)
def read_uploaded_csv_raw(file_bytes: bytes) -> pd.DataFrame:
    from io import BytesIO
    return pd.read_csv(BytesIO(file_bytes))


def normalize_uploaded_schema(raw_df: pd.DataFrame) -> pd.DataFrame:
    """Allow flexible column mapping for arbitrary user-uploaded CSVs."""
    required_cols = ["order_timestamp", "unit_price", "order_quantity", "sub_category"]
    missing = [c for c in required_cols if c not in raw_df.columns]
    cols = list(raw_df.columns)

    if missing:
        with st.expander("🔗 Map Uploaded CSV Columns to Pipeline Schema", expanded=True):
            st.info(
                "Your CSV uses different column names. Map the required fields below to run the pipeline:"
            )
            mc1, mc2, mc3, mc4 = st.columns(4)
            ts_col = mc1.selectbox("Timestamp Column", cols, index=0)
            price_col = mc2.selectbox("Unit Price Column", cols, index=min(1, len(cols) - 1))
            qty_col = mc3.selectbox("Order Quantity Column", cols, index=min(2, len(cols) - 1))
            cat_col = mc4.selectbox("Sub-Category Column", cols, index=min(3, len(cols) - 1))

            mapped = raw_df.rename(
                columns={
                    ts_col: "order_timestamp",
                    price_col: "unit_price",
                    qty_col: "order_quantity",
                    cat_col: "sub_category",
                }
            ).copy()
    else:
        mapped = raw_df.copy()

    # Auto-populate optional columns with sensible defaults if absent
    n = len(mapped)
    if "order_id" not in mapped.columns:
        mapped["order_id"] = [f"CSV-{i:06d}" for i in range(n)]
    if "customer_id" not in mapped.columns:
        mapped["customer_id"] = [f"CUST-{i % max(1, n // 2):05d}" for i in range(n)]
    if "customer_region" not in mapped.columns:
        mapped["customer_region"] = "North America"
    if "brand" not in mapped.columns:
        mapped["brand"] = "Generic"
    if "discount_pct" not in mapped.columns:
        mapped["discount_pct"] = 0.0
    if "unit_cost" not in mapped.columns:
        mapped["unit_cost"] = pd.to_numeric(mapped["unit_price"], errors="coerce").fillna(50.0) * 0.72
    if "review_score" not in mapped.columns:
        mapped["review_score"] = 4.2
    if "conversion_rate" not in mapped.columns:
        mapped["conversion_rate"] = 0.06
    if "stock_on_hand" not in mapped.columns:
        mapped["stock_on_hand"] = 150
    return mapped


# --- Sidebar ---
with st.sidebar:
    st.markdown("## ⚡ Pipeline Controls")
    data_source = st.radio(
        "Dataset Source",
        ["Synthetic Amazon Electronics Logs", "Upload Custom CSV"],
        index=0,
    )

    uploaded_file = None
    n_rows = 25000
    seed = 42
    if data_source == "Synthetic Amazon Electronics Logs":
        n_rows = st.slider("Raw Dataset Size (rows)", 5000, 50000, 25000, step=5000)
        seed = st.number_input("Random Seed", min_value=1, max_value=9999, value=42)
    else:
        uploaded_file = st.file_uploader("Upload Sales CSV", type=["csv"])

    st.markdown("---")
    st.markdown("### 🧹 Statistical Integrity")
    apply_iqr = st.toggle(
        "Apply IQR Outlier Removal (1.5 × IQR)",
        value=True,
        help="Flags and removes extreme unit_price and order_quantity outliers using IQR = Q3 - Q1.",
    )

if uploaded_file is not None:
    uploaded_raw = read_uploaded_csv_raw(uploaded_file.getvalue())
    raw_df = normalize_uploaded_schema(uploaded_raw)
    clean_df, flagged_df, report = clean_and_preprocess(
        raw_df, remove_outliers=apply_iqr
    )
else:
    raw_df, clean_df, flagged_df, report = load_and_process_synthetic(
        n_rows=n_rows, seed=int(seed), remove_outliers=apply_iqr
    )

# Dynamic Sidebar Filters
with st.sidebar:
    st.markdown("---")
    st.markdown("### 🎛️ Segment Filters")
    all_years = sorted(clean_df["order_year"].unique().tolist())
    sel_years = st.multiselect("Order Year", all_years, default=all_years)

    all_cats = sorted(clean_df["sub_category"].unique().tolist())
    sel_cats = st.multiselect("Electronics Sub-Category", all_cats, default=all_cats)

    all_regions = sorted(clean_df["customer_region"].unique().tolist())
    sel_regions = st.multiselect("Customer Region", all_regions, default=all_regions)

    available_tiers = [t for t in TIER_ORDER if t in clean_df["pricing_tier"].unique()]
    sel_tiers = st.multiselect("Pricing Tier", available_tiers, default=available_tiers)

filtered_df = clean_df[
    clean_df["order_year"].isin(sel_years)
    & clean_df["sub_category"].isin(sel_cats)
    & clean_df["customer_region"].isin(sel_regions)
    & clean_df["pricing_tier"].isin(sel_tiers)
].copy()

# Editorial Header with Dual-Capsule Status Pills
active_filter_count = (
    (len(sel_years) < len(all_years))
    + (len(sel_cats) < len(all_cats))
    + (len(sel_regions) < len(all_regions))
    + (len(sel_tiers) < len(available_tiers))
)
iqr_pill_cls = "capsule-pill-mint" if apply_iqr else "capsule-pill-amber"
iqr_pill_text = "IQR 1.5× Active" if apply_iqr else "Raw Outliers Included"

st.markdown(
    f"""
    <div class="editorial-header">
        <div>
            <div class="eyebrow-pill">⚡ Amazon Electronics · BI &amp; EDA Pipeline</div>
            <h1 class="hero-title">Sales Intelligence &amp; Behavioral Analytics</h1>
            <p class="hero-subtitle">
                Deterministic data cleansing, IQR statistical integrity, customer profiling, and capital-efficiency insights.
            </p>
        </div>
        <div class="capsule-group">
            <span class="capsule-pill {iqr_pill_cls}">● {iqr_pill_text}</span>
            <span class="capsule-pill capsule-pill-blue">Filters Active: {active_filter_count}</span>
            <span class="capsule-pill">{len(filtered_df):,} of {report.raw_rows:,} rows ({report.retention_rate_pct}%)</span>
        </div>
    </div>
    """,
    unsafe_allow_html=True,
)

if filtered_df.empty:
    st.warning("No records match the current filter selection. Please broaden your sidebar filters.")
    st.stop()

# Compute analytical tables
desc_stats = compute_descriptive_stats(filtered_df)
cat_eff = compute_category_efficiency(filtered_df)
cat_tier = compute_category_tier_matrix(filtered_df)
hourly = compute_hourly_profile(filtered_df)
monthly = compute_monthly_timeseries(filtered_df)
corr = compute_correlation_matrix(filtered_df)
insights = generate_strategic_insights(filtered_df)
kpis = insights["kpis"]

# Tabs
tab_exec, tab_clean, tab_eda, tab_strategy, tab_export = st.tabs([
    "📊 Executive Overview",
    "🧹 Cleansing & IQR Integrity",
    "🔍 Customer Profiling & EDA",
    "🚀 Strategic Insights",
    "🖼️ Figures & Data Explorer",
])

# ==============================================================================
# TAB 1: EXECUTIVE OVERVIEW
# ==============================================================================
with tab_exec:
    c1, c2, c3, c4, c5 = st.columns(5)
    c1.markdown(
        f"""
        <div class="kpi-card">
            <div class="kpi-label">Net Revenue</div>
            <div class="kpi-value">${kpis['total_net_revenue']:,.0f}</div>
            <div class="kpi-delta">Q4 Seasonal Lift: +{kpis['q4_revenue_lift_pct']}%</div>
        </div>
        """,
        unsafe_allow_html=True,
    )
    c2.markdown(
        f"""
        <div class="kpi-card">
            <div class="kpi-label">Gross Profit</div>
            <div class="kpi-value">${kpis['total_profit']:,.0f}</div>
            <div class="kpi-delta">Margin: {kpis['overall_margin_pct']}%</div>
        </div>
        """,
        unsafe_allow_html=True,
    )
    c3.markdown(
        f"""
        <div class="kpi-card">
            <div class="kpi-label">Orders &amp; Units</div>
            <div class="kpi-value">{kpis['total_orders']:,}</div>
            <div class="kpi-delta">{kpis['total_units_sold']:,} units sold</div>
        </div>
        """,
        unsafe_allow_html=True,
    )
    c4.markdown(
        f"""
        <div class="kpi-card">
            <div class="kpi-label">Avg Order Value</div>
            <div class="kpi-value">${kpis['avg_order_value']:,.2f}</div>
            <div class="kpi-delta kpi-delta-amber">Peak: {kpis['peak_hours']}</div>
        </div>
        """,
        unsafe_allow_html=True,
    )
    c5.markdown(
        f"""
        <div class="kpi-card">
            <div class="kpi-label">Customer Sentiment</div>
            <div class="kpi-value">{kpis['avg_review_score']:.2f} ★</div>
            <div class="kpi-delta">Conv. Rate: {kpis['avg_conversion_pct']:.2f}%</div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    st.markdown("<br>", unsafe_allow_html=True)
    col_ts, col_cat = st.columns([1.25, 1.0])

    with col_ts:
        fig_ts = go.Figure()
        fig_ts.add_trace(
            go.Scatter(
                x=monthly["order_month"],
                y=monthly["net_revenue"],
                mode="lines+markers",
                name="Monthly Net Revenue",
                line=dict(color="#0D99FF", width=3),
                fill="tozeroy",
                fillcolor="rgba(13, 153, 255, 0.08)",
            )
        )
        fig_ts.add_trace(
            go.Scatter(
                x=monthly["order_month"],
                y=monthly["rolling_3m_revenue"],
                mode="lines",
                name="3-Month Rolling Avg",
                line=dict(color="#111111", width=2.2, dash="dash"),
            )
        )
        fig_ts.update_layout(
            **PLOTLY_LAYOUT,
            title="Monthly Net Revenue & 3-Month Rolling Trend",
            xaxis_title="Month",
            yaxis_title="Net Revenue ($ USD)",
            legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1),
            height=410,
        )
        st.plotly_chart(fig_ts, use_container_width=True)

    with col_cat:
        cat_sorted = cat_eff.sort_values("net_revenue", ascending=True)
        fig_cat = px.bar(
            cat_sorted,
            x="net_revenue",
            y="sub_category",
            orientation="h",
            color="profit_margin_pct",
            color_continuous_scale="Tealgrn",
            text=cat_sorted["net_revenue"].apply(lambda v: f"${v/1e3:,.0f}K"),
            title="Net Revenue & Margin % by Sub-Category",
            labels={"net_revenue": "Net Revenue ($)", "sub_category": "", "profit_margin_pct": "Margin %"},
        )
        fig_cat.update_traces(textposition="outside")
        fig_cat.update_layout(**PLOTLY_LAYOUT, height=410)
        st.plotly_chart(fig_cat, use_container_width=True)

# ==============================================================================
# TAB 2: CLEANSING & IQR INTEGRITY
# ==============================================================================
with tab_clean:
    st.markdown("### Pipeline Audit Trail")
    a1, a2, a3, a4, a5 = st.columns(5)
    a1.metric("Raw Records Ingested", f"{report.raw_rows:,}")
    a2.metric("Duplicates Dropped", f"{report.duplicates_removed:,}")
    a3.metric("Text Fields Normalized", f"{report.text_fields_normalized:,}")
    a4.metric("IQR Outliers Flagged", f"{report.total_outliers_removed:,}")
    a5.metric("Clean Retention Rate", f"{report.retention_rate_pct}%")

    st.markdown("---")
    c_iqr, c_imp = st.columns([1.2, 1.0])

    with c_iqr:
        st.markdown("#### IQR Statistical Thresholds ($\text{IQR} = Q_3 - Q_1$)")
        iqr_df = pd.DataFrame(report.iqr_bounds)
        st.dataframe(iqr_df, use_container_width=True, hide_index=True)

        fig_box = go.Figure()
        fig_box.add_trace(
            go.Box(
                y=flagged_df["unit_price"],
                name="Raw (With Outliers)",
                marker_color="#F43F5E",
                boxpoints="outliers",
            )
        )
        fig_box.add_trace(
            go.Box(
                y=flagged_df.loc[~flagged_df["is_outlier"], "unit_price"],
                name="Post-IQR Clean",
                marker_color="#34D399",
                boxpoints="outliers",
            )
        )
        fig_box.update_layout(
            **PLOTLY_LAYOUT,
            title="Unit Price Distribution: Raw vs. Post-IQR Cleansing",
            yaxis_title="Unit Price ($ USD)",
            height=360,
        )
        st.plotly_chart(fig_box, use_container_width=True)

    with c_imp:
        st.markdown("#### Deterministic Missing Value Imputation")
        imp_df = pd.DataFrame(
            [{"Column": k, "Imputed Count": v} for k, v in report.missing_values_imputed.items()]
        )
        fig_imp = px.bar(
            imp_df,
            x="Imputed Count",
            y="Column",
            orientation="h",
            color="Imputed Count",
            color_continuous_scale="Blues",
            title="Missing Values Resolved via Group-Median / Mode",
        )
        fig_imp.update_layout(**PLOTLY_LAYOUT, height=455)
        st.plotly_chart(fig_imp, use_container_width=True)

# ==============================================================================
# TAB 3: CUSTOMER PROFILING & EDA
# ==============================================================================
with tab_eda:
    col_hr, col_dist = st.columns(2)
    with col_hr:
        fig_hr = px.bar(
            hourly,
            x="order_hour",
            y="orders",
            color="avg_order_value",
            color_continuous_scale="Sunsetdark",
            title="Peak Purchasing Hours (Order Volume & AOV)",
            labels={"order_hour": "Hour of Day (00–23)", "orders": "Orders", "avg_order_value": "AOV ($)"},
        )
        fig_hr.update_layout(**PLOTLY_LAYOUT, height=390)
        st.plotly_chart(fig_hr, use_container_width=True)

    with col_dist:
        fig_hist = px.histogram(
            filtered_df,
            x="unit_price",
            color="pricing_tier",
            nbins=45,
            barmode="overlay",
            category_orders={"pricing_tier": TIER_ORDER},
            title="Unit Price Distribution by Pricing Tier",
            labels={"unit_price": "Unit Price ($ USD)", "pricing_tier": "Pricing Tier"},
        )
        fig_hist.update_layout(**PLOTLY_LAYOUT, height=390)
        st.plotly_chart(fig_hist, use_container_width=True)

    col_corr, col_tier = st.columns([1.0, 1.2])
    with col_corr:
        fig_hm = px.imshow(
            corr,
            text_auto=".2f",
            color_continuous_scale="RdBu_r",
            zmin=-1,
            zmax=1,
            title="Correlation Matrix (Price, Reviews, Conversion & Profit)",
        )
        fig_hm.update_layout(**PLOTLY_LAYOUT, height=430)
        st.plotly_chart(fig_hm, use_container_width=True)

    with col_tier:
        st.markdown("#### Multi-Index Matrix: Sub-Category × Pricing Tier")
        st.dataframe(cat_tier, use_container_width=True, height=390, hide_index=True)

    st.markdown("---")
    st.markdown("#### 👥 Customer Repeat-Buyer & RFM Segmentation")
    rfm_df, rfm_kpis = compute_customer_rfm(filtered_df)
    r1, r2, r3 = st.columns(3)
    r1.metric("Unique Customers", f"{rfm_kpis['unique_customers']:,}")
    r2.metric("Repeat Buyer Rate", f"{rfm_kpis['repeat_buyer_rate_pct']}%")
    r3.metric("Avg Customer Lifetime Value", f"${rfm_kpis['avg_customer_ltv']:,.2f}")

    rc1, rc2 = st.columns([1.0, 1.15])
    with rc1:
        fig_rfm = px.bar(
            rfm_df.sort_values("total_revenue", ascending=True),
            x="total_revenue",
            y="segment",
            orientation="h",
            color="share_pct",
            color_continuous_scale="Blues",
            text=rfm_df.sort_values("total_revenue", ascending=True)["share_pct"].apply(lambda v: f"{v:.1f}%"),
            title="Revenue & Share by Customer RFM Segment",
            labels={"total_revenue": "Total Net Revenue ($)", "segment": "", "share_pct": "Customer Share %"},
        )
        fig_rfm.update_traces(textposition="outside")
        fig_rfm.update_layout(**PLOTLY_LAYOUT, height=330)
        st.plotly_chart(fig_rfm, use_container_width=True)
    with rc2:
        st.dataframe(rfm_df, use_container_width=True, hide_index=True, height=310)

    with st.expander("📐 Full Descriptive Statistics (Mean, Median, Variance, Skewness)", expanded=False):
        st.dataframe(desc_stats, use_container_width=True, hide_index=True)

# ==============================================================================
# TAB 4: STRATEGIC INSIGHTS & CAPITAL EFFICIENCY
# ==============================================================================
with tab_strategy:
    col_quad, col_recs = st.columns([1.15, 1.0])

    with col_quad:
        fig_quad = px.scatter(
            cat_eff,
            x="turnover_velocity",
            y="capital_efficiency_ratio",
            size="net_revenue",
            color="profit_margin_pct",
            text="sub_category",
            color_continuous_scale="Viridis",
            title="Category Capital Efficiency vs. Turnover Velocity",
            labels={
                "turnover_velocity": "Product Turnover Velocity (Units per Avg Stock)",
                "capital_efficiency_ratio": "Capital Efficiency (Profit per Inventory Cost)",
                "profit_margin_pct": "Margin %",
            },
        )
        fig_quad.update_traces(textposition="top center")
        fig_quad.update_layout(**PLOTLY_LAYOUT, height=460)
        st.plotly_chart(fig_quad, use_container_width=True)

    with col_recs:
        st.markdown("### Actionable Business Recommendations")
        for rec in insights["recommendations"]:
            is_high = rec["priority"].lower() == "high"
            card_cls = "rec-card-high" if is_high else "rec-card-medium"
            badge_cls = "badge-high" if is_high else "badge-medium"
            st.markdown(
                f"""
                <div class="rec-card {card_cls}">
                    <div style="display:flex; justify-content:space-between; align-items:center; margin-bottom:0.45rem;">
                        <strong style="font-size:1.02rem; color:#0A0A0A;">{rec['pillar']}</strong>
                        <span class="badge {badge_cls}">{rec['priority']} Priority</span>
                    </div>
                    <p style="margin:0 0 0.45rem 0; color:#555555; font-size:0.9rem;">
                        <strong>Finding:</strong> {rec['finding']}
                    </p>
                    <p style="margin:0; color:#0D99FF; font-size:0.9rem;">
                        <strong>Recommended Action:</strong> {rec['action']}
                    </p>
                </div>
                """,
                unsafe_allow_html=True,
            )

    st.markdown("---")
    st.markdown("### 🎛️ Interactive What-If Pricing & Discount Simulator")
    sim_col1, sim_col2, sim_col3 = st.columns(3)
    sim_tier = sim_col1.selectbox(
        "Target Pricing Tier",
        ["All Tiers"] + [t for t in TIER_ORDER if t in filtered_df["pricing_tier"].unique()],
    )
    sim_discount = sim_col2.slider("Proposed Discount (%)", 0, 35, 15, step=1)
    sim_elasticity = sim_col3.slider("Price Elasticity Assumption", 0.5, 2.5, 1.35, step=0.05)

    sim = simulate_pricing_impact(
        filtered_df,
        target_tier=sim_tier,
        proposed_discount_pct=float(sim_discount),
        elasticity=float(sim_elasticity),
    )
    sm1, sm2, sm3, sm4 = st.columns(4)
    sm1.metric(
        "Projected Net Revenue",
        f"${sim['projected_revenue']:,.0f}",
        delta=f"${sim['revenue_delta']:+,.0f}",
    )
    sm2.metric(
        "Projected Gross Profit",
        f"${sim['projected_profit']:,.0f}",
        delta=f"${sim['profit_delta']:+,.0f}",
    )
    sm3.metric(
        "Projected Units Sold",
        f"{sim['projected_units']:,.0f}",
        delta=f"{sim['projected_units'] - sim['base_units']:+,.0f} units",
    )
    sm4.metric(
        "Projected Conversion Rate",
        f"{sim['projected_conv_pct']:.2f}%",
    )

    st.markdown("#### Category Efficiency & Inventory Leaderboard")
    st.dataframe(cat_eff, use_container_width=True, hide_index=True)

# ==============================================================================
# TAB 5: PUBLICATION FIGURES & DATA EXPLORER
# ==============================================================================
with tab_export:
    st.markdown("### Publication-Grade Matplotlib & Seaborn Figures")
    if st.button("🎨 Render & Save Static Figures to exports/figures/"):
        fig_dir = PROJECT_ROOT / "exports" / "figures"
        paths = generate_all_figures(filtered_df, monthly, cat_eff, corr, fig_dir)
        st.success(f"Saved {len(paths)} high-DPI figures to `exports/figures/`.")

    fig_dir = PROJECT_ROOT / "exports" / "figures"
    existing_figs = sorted(fig_dir.glob("*.png")) if fig_dir.exists() else []
    if existing_figs:
        g1, g2 = st.columns(2)
        for idx, fig_path in enumerate(existing_figs):
            target_col = g1 if idx % 2 == 0 else g2
            with target_col:
                st.image(str(fig_path), caption=fig_path.name, use_container_width=True)
    else:
        st.info("Click the button above (or run `python -m src.run_pipeline`) to generate static Matplotlib/Seaborn PNGs.")

    st.markdown("---")
    st.markdown("### Clean Dataset Explorer & Export")
    d1, d2 = st.columns(2)
    with d1:
        st.download_button(
            "⬇️ Download Filtered Clean Dataset (CSV)",
            data=filtered_df.to_csv(index=False).encode("utf-8"),
            file_name="amazon_electronics_clean.csv",
            mime="text/csv",
        )
    with d2:
        summary_json = json.dumps(
            {"cleaning_report": report.to_dict(), "kpis": kpis, "recommendations": insights["recommendations"]},
            indent=2,
        )
        st.download_button(
            "⬇️ Download Pipeline Summary Report (JSON)",
            data=summary_json.encode("utf-8"),
            file_name="pipeline_summary.json",
            mime="application/json",
        )

    st.dataframe(filtered_df.head(250), use_container_width=True, height=340)
