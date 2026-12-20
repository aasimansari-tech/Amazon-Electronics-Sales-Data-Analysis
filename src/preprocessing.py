"""Subsystem 1: Data Ingestion, Cleansing, and Preprocessing.

Implements deterministic imputation, deduplication, schema enforcement
(datetime64 casting, text normalization), derived financial metrics, and
IQR-based outlier flagging (IQR = Q3 - Q1).
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Any

import numpy as np
import pandas as pd


CANONICAL_CATEGORIES: dict[str, str] = {
    "smartphones & accessories": "Smartphones & Accessories",
    "laptops & computing": "Laptops & Computing",
    "audio & headphones": "Audio & Headphones",
    "smart home & iot": "Smart Home & IoT",
    "gaming & peripherals": "Gaming & Peripherals",
    "cameras & optics": "Cameras & Optics",
    "wearables & fitness tech": "Wearables & Fitness Tech",
    "tv & home theater": "TV & Home Theater",
}


@dataclass
class IQRBounds:
    """IQR statistical thresholds for a numeric column."""

    column: str
    q1: float
    q3: float
    iqr: float
    lower_bound: float
    upper_bound: float
    outliers_flagged: int


@dataclass
class CleaningReport:
    """Audit trail of data cleansing and statistical integrity operations."""

    raw_rows: int
    duplicates_removed: int
    invalid_timestamps_dropped: int
    missing_values_imputed: dict[str, int]
    text_fields_normalized: int
    iqr_bounds: list[dict[str, Any]]
    total_outliers_removed: int
    clean_rows: int
    retention_rate_pct: float

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def _normalize_category(val: Any) -> Any:
    if pd.isna(val):
        return np.nan
    cleaned = " ".join(str(val).strip().split())
    key = cleaned.lower()
    return CANONICAL_CATEGORIES.get(key, cleaned.title())


def _normalize_brand(val: Any) -> Any:
    if pd.isna(val):
        return np.nan
    cleaned = " ".join(str(val).strip().split())
    upper_brands = {"hp", "lg", "jbl", "tcl", "dji", "asus"}
    if cleaned.lower() in upper_brands:
        return cleaned.upper()
    if cleaned.lower() == "tp-link":
        return "TP-Link"
    if cleaned.lower() == "logitech g":
        return "Logitech G"
    return cleaned.title()


def compute_iqr_bounds(series: pd.Series, multiplier: float = 1.5) -> tuple[float, float, float, float, float]:
    """Compute Q1, Q3, IQR = Q3 - Q1, and Tukey fences."""
    q1 = float(series.quantile(0.25))
    q3 = float(series.quantile(0.75))
    iqr = q3 - q1
    lower = q1 - multiplier * iqr
    upper = q3 + multiplier * iqr
    return q1, q3, iqr, lower, upper


def clean_and_preprocess(
    raw_df: pd.DataFrame,
    iqr_multiplier: float = 1.5,
    remove_outliers: bool = True,
) -> tuple[pd.DataFrame, pd.DataFrame, CleaningReport]:
    """Execute the full cleansing and schema enforcement pipeline.

    Parameters
    ----------
    raw_df : pd.DataFrame
        Raw e-commerce sales DataFrame.
    iqr_multiplier : float
        Tukey fence multiplier (default 1.5).
    remove_outliers : bool
        If True, returns unskewed DataFrame with IQR outliers excluded.

    Returns
    -------
    tuple[pd.DataFrame, pd.DataFrame, CleaningReport]
        (clean_df, flagged_df_with_outliers, cleaning_report)
    """
    df = raw_df.copy()
    raw_rows = len(df)

    # 1. Deduplication (exact rows and duplicate order_ids)
    before_dedup = len(df)
    df = df.drop_duplicates()
    if "order_id" in df.columns:
        df = df.drop_duplicates(subset=["order_id"], keep="first")
    duplicates_removed = before_dedup - len(df)

    # 2. Text field normalization
    normalized_count = 0
    if "sub_category" in df.columns:
        orig_cat = df["sub_category"].astype(str)
        df["sub_category"] = df["sub_category"].apply(_normalize_category)
        normalized_count += int((orig_cat != df["sub_category"].astype(str)).sum())

    if "brand" in df.columns:
        orig_brand = df["brand"].astype(str)
        df["brand"] = df["brand"].apply(_normalize_brand)
        normalized_count += int((orig_brand != df["brand"].astype(str)).sum())

    if "customer_region" in df.columns:
        df["customer_region"] = df["customer_region"].apply(
            lambda x: " ".join(str(x).strip().split()).title() if pd.notna(x) else np.nan
        )

    # 3. Unified datetime64 casting
    df["order_timestamp"] = pd.to_datetime(
        df["order_timestamp"], format="mixed", errors="coerce"
    )
    invalid_ts = int(df["order_timestamp"].isna().sum())
    df = df.dropna(subset=["order_timestamp"]).copy()
    df["order_timestamp"] = df["order_timestamp"].astype("datetime64[ns]")

    # 4. Deterministic imputation
    imputed_counts: dict[str, int] = {}

    if "sub_category" in df.columns:
        na_cat = int(df["sub_category"].isna().sum())
        if na_cat > 0:
            mode_cat = df["sub_category"].mode().iloc[0] if not df["sub_category"].mode().empty else "Uncategorized Electronics"
            df["sub_category"] = df["sub_category"].fillna(mode_cat)
        imputed_counts["sub_category"] = na_cat

    if "customer_region" in df.columns:
        na_reg = int(df["customer_region"].isna().sum())
        if na_reg > 0:
            mode_reg = df["customer_region"].mode().iloc[0] if not df["customer_region"].mode().empty else "North America"
            df["customer_region"] = df["customer_region"].fillna(mode_reg)
        imputed_counts["customer_region"] = na_reg

    for num_col in ["unit_price", "review_score", "conversion_rate", "order_quantity", "unit_cost", "discount_pct"]:
        if num_col not in df.columns:
            continue
        df[num_col] = pd.to_numeric(df[num_col], errors="coerce")
        na_num = int(df[num_col].isna().sum())
        if na_num > 0:
            if "sub_category" in df.columns:
                group_medians = df.groupby("sub_category")[num_col].transform("median")
                df[num_col] = df[num_col].fillna(group_medians)
            df[num_col] = df[num_col].fillna(df[num_col].median())
        imputed_counts[num_col] = na_num

    # Enforce numeric types
    df["order_quantity"] = df["order_quantity"].round().astype(int)
    df["review_score"] = df["review_score"].clip(1.0, 5.0).round(1)
    df["conversion_rate"] = df["conversion_rate"].clip(0.0, 1.0).round(4)

    # 5. IQR Outlier Flagging (IQR = Q3 - Q1)
    iqr_reports: list[dict[str, Any]] = []
    df["is_price_outlier"] = False
    df["is_qty_outlier"] = False

    for col, flag_col in [("unit_price", "is_price_outlier"), ("order_quantity", "is_qty_outlier")]:
        q1, q3, iqr, lower, upper = compute_iqr_bounds(df[col], multiplier=iqr_multiplier)
        # Prices/quantities cannot be negative; clamp lower fence at 0 for interpretability
        effective_lower = max(0.0, lower)
        mask = (df[col] < effective_lower) | (df[col] > upper)
        df[flag_col] = mask
        bounds = IQRBounds(
            column=col,
            q1=round(q1, 2),
            q3=round(q3, 2),
            iqr=round(iqr, 2),
            lower_bound=round(effective_lower, 2),
            upper_bound=round(upper, 2),
            outliers_flagged=int(mask.sum()),
        )
        iqr_reports.append(asdict(bounds))

    df["is_outlier"] = df["is_price_outlier"] | df["is_qty_outlier"]
    total_outliers = int(df["is_outlier"].sum())

    # 6. Derived temporal & financial schema columns
    def _enrich_features(frame: pd.DataFrame) -> pd.DataFrame:
        out = frame.copy()
        out["gross_revenue"] = (out["unit_price"] * out["order_quantity"]).round(2)
        out["net_revenue"] = (
            out["gross_revenue"] * (1.0 - out["discount_pct"] / 100.0)
        ).round(2)
        out["total_cost"] = (out["unit_cost"] * out["order_quantity"]).round(2)
        out["profit"] = (out["net_revenue"] - out["total_cost"]).round(2)
        out["profit_margin_pct"] = np.where(
            out["net_revenue"] > 0,
            (out["profit"] / out["net_revenue"] * 100.0).round(2),
            0.0,
        )

        out["order_year"] = out["order_timestamp"].dt.year
        out["order_month"] = out["order_timestamp"].dt.to_period("M").astype(str)
        out["order_quarter"] = out["order_timestamp"].dt.to_period("Q").astype(str)
        out["order_hour"] = out["order_timestamp"].dt.hour
        out["day_of_week"] = out["order_timestamp"].dt.day_name()

        out["pricing_tier"] = pd.cut(
            out["unit_price"],
            bins=[-np.inf, 75.0, 250.0, 600.0, np.inf],
            labels=["Budget (<$75)", "Mid-Range ($75-$250)", "Premium ($250-$600)", "Luxury (>$600)"],
        ).astype(str)
        return out

    flagged_df = _enrich_features(df)
    if remove_outliers:
        clean_df = flagged_df[~flagged_df["is_outlier"]].copy().reset_index(drop=True)
    else:
        clean_df = flagged_df.copy().reset_index(drop=True)

    clean_rows = len(clean_df)
    retention_pct = round((clean_rows / raw_rows * 100.0) if raw_rows > 0 else 0.0, 2)

    report = CleaningReport(
        raw_rows=raw_rows,
        duplicates_removed=duplicates_removed,
        invalid_timestamps_dropped=invalid_ts,
        missing_values_imputed=imputed_counts,
        text_fields_normalized=normalized_count,
        iqr_bounds=iqr_reports,
        total_outliers_removed=total_outliers,
        clean_rows=clean_rows,
        retention_rate_pct=retention_pct,
    )

    return clean_df, flagged_df, report
