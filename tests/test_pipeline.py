"""Unit tests for the Amazon Electronics Sales Data Analysis & EDA Pipeline."""

from __future__ import annotations

import pandas as pd
import pytest

from src.data_generator import generate_raw_sales_data
from src.eda_insights import (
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
from src.preprocessing import clean_and_preprocess, compute_iqr_bounds
from src.visualizations import generate_all_figures


def test_iqr_bounds_calculation():
    s = pd.Series([10, 20, 30, 40, 50, 60, 70, 80, 90, 1000])
    q1, q3, iqr, lower, upper = compute_iqr_bounds(s, multiplier=1.5)
    assert iqr == pytest.approx(q3 - q1)
    assert 1000 > upper


def test_generator_and_cleaning_pipeline():
    raw_df = generate_raw_sales_data(n_rows=1000, seed=7)
    assert len(raw_df) > 1000  # includes injected duplicates
    assert raw_df.isna().sum().sum() > 0

    clean_df, flagged_df, report = clean_and_preprocess(raw_df, remove_outliers=True)
    assert report.duplicates_removed > 0
    assert report.total_outliers_removed > 0
    assert len(clean_df) < len(flagged_df)
    assert clean_df.isna().sum().sum() == 0
    assert pd.api.types.is_datetime64_any_dtype(clean_df["order_timestamp"])
    assert not clean_df["is_outlier"].any()


def test_eda_and_visualizations(tmp_path):
    raw_df = generate_raw_sales_data(n_rows=1200, seed=11)
    clean_df, _, _ = clean_and_preprocess(raw_df, remove_outliers=True)

    desc = compute_descriptive_stats(clean_df)
    assert "mean" in desc.columns and "skew" in desc.columns

    cat_tier = compute_category_tier_matrix(clean_df)
    assert not cat_tier.empty

    hourly = compute_hourly_profile(clean_df)
    assert len(hourly) <= 24

    monthly = compute_monthly_timeseries(clean_df)
    assert "rolling_3m_revenue" in monthly.columns

    corr = compute_correlation_matrix(clean_df)
    assert corr.shape[0] == corr.shape[1]

    cat_eff = compute_category_efficiency(clean_df)
    assert "capital_efficiency_ratio" in cat_eff.columns
    assert "turnover_velocity" in cat_eff.columns

    insights = generate_strategic_insights(clean_df)
    assert len(insights["recommendations"]) == 3
    assert insights["kpis"]["total_orders"] == len(clean_df)

    fig_paths = generate_all_figures(clean_df, monthly, cat_eff, corr, tmp_path)
    assert len(fig_paths) == 4
    for p in fig_paths.values():
        assert p.exists() and p.stat().st_size > 0


def test_rfm_and_pricing_simulator():
    raw_df = generate_raw_sales_data(n_rows=1000, seed=99)
    clean_df, _, _ = clean_and_preprocess(raw_df, remove_outliers=True)

    rfm_df, rfm_kpis = compute_customer_rfm(clean_df)
    assert not rfm_df.empty
    assert rfm_kpis["unique_customers"] > 0
    assert 0.0 <= rfm_kpis["repeat_buyer_rate_pct"] <= 100.0

    sim = simulate_pricing_impact(
        clean_df, target_tier="All Tiers", proposed_discount_pct=20.0, elasticity=1.4
    )
    assert sim["projected_units"] >= sim["base_units"]
    assert sim["projected_revenue"] > 0
