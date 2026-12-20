"""End-to-end runner for the Amazon Electronics Sales Data Analysis & EDA Pipeline."""

from __future__ import annotations

import json
from pathlib import Path

from src.data_generator import generate_raw_sales_data
from src.eda_insights import (
    compute_category_efficiency,
    compute_category_tier_matrix,
    compute_correlation_matrix,
    compute_descriptive_stats,
    compute_hourly_profile,
    compute_monthly_timeseries,
    generate_strategic_insights,
)
from src.preprocessing import clean_and_preprocess
from src.visualizations import generate_all_figures


PROJECT_ROOT = Path(__file__).resolve().parent.parent


def run_pipeline(n_rows: int = 25000, seed: int = 42) -> dict:
    """Execute ingestion, cleansing, EDA, visualization, and report export."""
    raw_path = PROJECT_ROOT / "data" / "raw" / "amazon_electronics_raw.csv"
    clean_path = PROJECT_ROOT / "data" / "processed" / "amazon_electronics_clean.csv"
    figures_dir = PROJECT_ROOT / "exports" / "figures"
    reports_dir = PROJECT_ROOT / "exports" / "reports"
    reports_dir.mkdir(parents=True, exist_ok=True)
    clean_path.parent.mkdir(parents=True, exist_ok=True)

    # 1. Generate / ingest raw logs
    raw_df = generate_raw_sales_data(n_rows=n_rows, seed=seed, output_path=raw_path)

    # 2. Cleanse & preprocess
    clean_df, _, cleaning_report = clean_and_preprocess(raw_df)
    clean_df.to_csv(clean_path, index=False)

    # 3. EDA & Strategic Insights
    desc_stats = compute_descriptive_stats(clean_df)
    cat_eff = compute_category_efficiency(clean_df)
    cat_tier = compute_category_tier_matrix(clean_df)
    hourly = compute_hourly_profile(clean_df)
    monthly = compute_monthly_timeseries(clean_df)
    corr = compute_correlation_matrix(clean_df)
    insights = generate_strategic_insights(clean_df)

    # 4. Generate Matplotlib & Seaborn figures
    fig_paths = generate_all_figures(clean_df, monthly, cat_eff, corr, figures_dir)

    # 5. Export JSON summary report
    summary_payload = {
        "cleaning_report": cleaning_report.to_dict(),
        "kpis": insights["kpis"],
        "recommendations": insights["recommendations"],
        "figures": {k: str(v.relative_to(PROJECT_ROOT)) for k, v in fig_paths.items()},
    }
    report_path = reports_dir / "pipeline_summary.json"
    report_path.write_text(json.dumps(summary_payload, indent=2), encoding="utf-8")

    # Export key analytical tables
    desc_stats.to_csv(reports_dir / "descriptive_stats.csv", index=False)
    cat_eff.to_csv(reports_dir / "category_efficiency.csv", index=False)
    cat_tier.to_csv(reports_dir / "category_tier_matrix.csv", index=False)
    hourly.to_csv(reports_dir / "hourly_profile.csv", index=False)
    monthly.to_csv(reports_dir / "monthly_timeseries.csv", index=False)

    return summary_payload


if __name__ == "__main__":
    result = run_pipeline()
    print("Pipeline completed successfully.")
    print(json.dumps(result["kpis"], indent=2))
