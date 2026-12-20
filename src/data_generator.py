"""Synthetic large-scale Amazon Electronics sales dataset generator.

Generates realistic e-commerce logs with intentional data quality anomalies
(missing values, duplicate rows, mixed timestamp formats, inconsistent text
casing/whitespace, and pricing/volume outliers) to exercise the cleansing
and IQR thresholding pipeline.
"""

from __future__ import annotations

from pathlib import Path
from typing import Optional

import numpy as np
import pandas as pd


CATEGORY_SPECS: dict[str, dict] = {
    "Smartphones & Accessories": {
        "weight": 0.22,
        "price_mean": 340.0,
        "price_std": 240.0,
        "min_price": 14.99,
        "margin": 0.24,
        "base_rating": 4.25,
        "base_conv": 0.068,
        "brands": ["Apple", "Samsung", "Anker", "Spigen", "Google", "OnePlus"],
    },
    "Laptops & Computing": {
        "weight": 0.16,
        "price_mean": 780.0,
        "price_std": 420.0,
        "min_price": 49.99,
        "margin": 0.19,
        "base_rating": 4.32,
        "base_conv": 0.041,
        "brands": ["Lenovo", "Dell", "HP", "Apple", "ASUS", "Logitech"],
    },
    "Audio & Headphones": {
        "weight": 0.18,
        "price_mean": 145.0,
        "price_std": 110.0,
        "min_price": 19.99,
        "margin": 0.34,
        "base_rating": 4.40,
        "base_conv": 0.082,
        "brands": ["Sony", "Bose", "JBL", "Sennheiser", "Beats", "Soundcore"],
    },
    "Smart Home & IoT": {
        "weight": 0.13,
        "price_mean": 95.0,
        "price_std": 65.0,
        "min_price": 15.99,
        "margin": 0.38,
        "base_rating": 4.18,
        "base_conv": 0.075,
        "brands": ["Amazon", "Ring", "TP-Link", "Philips Hue", "Google", "Wyze"],
    },
    "Gaming & Peripherals": {
        "weight": 0.12,
        "price_mean": 165.0,
        "price_std": 135.0,
        "min_price": 24.99,
        "margin": 0.31,
        "base_rating": 4.45,
        "base_conv": 0.079,
        "brands": ["Razer", "Logitech G", "Corsair", "SteelSeries", "Sony", "Nintendo"],
    },
    "Cameras & Optics": {
        "weight": 0.06,
        "price_mean": 520.0,
        "price_std": 360.0,
        "min_price": 39.99,
        "margin": 0.22,
        "base_rating": 4.38,
        "base_conv": 0.036,
        "brands": ["Canon", "Sony", "Nikon", "GoPro", "DJI", "Fujifilm"],
    },
    "Wearables & Fitness Tech": {
        "weight": 0.07,
        "price_mean": 195.0,
        "price_std": 120.0,
        "min_price": 29.99,
        "margin": 0.33,
        "base_rating": 4.22,
        "base_conv": 0.064,
        "brands": ["Garmin", "Apple", "Fitbit", "Samsung", "Whoop", "Amazfit"],
    },
    "TV & Home Theater": {
        "weight": 0.06,
        "price_mean": 610.0,
        "price_std": 390.0,
        "min_price": 79.99,
        "margin": 0.21,
        "base_rating": 4.28,
        "base_conv": 0.038,
        "brands": ["LG", "Samsung", "Sony", "TCL", "Sonos", "Hisense"],
    },
}

REGIONS = ["North America", "Europe", "Asia Pacific", "Latin America"]
REGION_WEIGHTS = [0.48, 0.27, 0.18, 0.07]


def _format_mixed_timestamps(ts_series: pd.Series, rng: np.random.Generator) -> list[str]:
    """Format timestamps into mixed string patterns to simulate messy logs."""
    formats = [
        "%Y-%m-%d %H:%M:%S",
        "%m/%d/%Y %I:%M %p",
        "%d-%b-%Y %H:%M",
        "%Y-%m-%dT%H:%M:%S",
    ]
    chosen = rng.choice(len(formats), size=len(ts_series), p=[0.55, 0.20, 0.15, 0.10])
    return [ts.strftime(formats[idx]) for ts, idx in zip(ts_series, chosen)]


def generate_raw_sales_data(
    n_rows: int = 25000,
    seed: int = 42,
    output_path: Optional[Path] = None,
) -> pd.DataFrame:
    """Generate a realistic raw Amazon Electronics sales DataFrame.

    Parameters
    ----------
    n_rows : int
        Base number of unique transactions before injecting duplicates.
    seed : int
        Random seed for reproducibility.
    output_path : Optional[Path]
        If provided, writes the raw CSV to this path.

    Returns
    -------
    pd.DataFrame
        Raw, uncleaned sales dataset with realistic anomalies.
    """
    rng = np.random.default_rng(seed)

    categories = list(CATEGORY_SPECS.keys())
    cat_weights = [CATEGORY_SPECS[c]["weight"] for c in categories]
    chosen_cats = rng.choice(categories, size=n_rows, p=cat_weights)

    # Hour-of-day weights: lunch bump (12-14) and evening peak (19-22)
    hour_weights = np.array([
        0.015, 0.010, 0.008, 0.008, 0.010, 0.015,
        0.025, 0.035, 0.045, 0.050, 0.052, 0.055,
        0.068, 0.065, 0.052, 0.048, 0.050, 0.058,
        0.068, 0.082, 0.088, 0.075, 0.045, 0.025,
    ])
    hour_weights /= hour_weights.sum()

    # Month weights across 2024-2025 with Q4 holiday surge
    month_weights = np.array([
        0.065, 0.060, 0.068, 0.070, 0.074, 0.078,
        0.086, 0.078, 0.076, 0.082, 0.125, 0.138,
    ])
    month_weights /= month_weights.sum()

    years = rng.choice([2024, 2025], size=n_rows, p=[0.47, 0.53])
    months = rng.choice(np.arange(1, 13), size=n_rows, p=month_weights)
    days = rng.integers(1, 29, size=n_rows)
    hours = rng.choice(np.arange(24), size=n_rows, p=hour_weights)
    minutes = rng.integers(0, 60, size=n_rows)
    seconds = rng.integers(0, 60, size=n_rows)

    timestamps = pd.to_datetime(
        {
            "year": years,
            "month": months,
            "day": days,
            "hour": hours,
            "minute": minutes,
            "second": seconds,
        }
    )

    prices = np.empty(n_rows, dtype=float)
    unit_costs = np.empty(n_rows, dtype=float)
    ratings = np.empty(n_rows, dtype=float)
    conv_rates = np.empty(n_rows, dtype=float)
    brands = np.empty(n_rows, dtype=object)
    quantities = rng.choice([1, 2, 3, 4, 5], size=n_rows, p=[0.66, 0.20, 0.08, 0.04, 0.02]).astype(float)

    for cat, spec in CATEGORY_SPECS.items():
        mask = chosen_cats == cat
        count = int(mask.sum())
        if count == 0:
            continue

        cat_prices = rng.gamma(
            shape=max(1.5, (spec["price_mean"] / spec["price_std"]) ** 2),
            scale=(spec["price_std"] ** 2) / spec["price_mean"],
            size=count,
        )
        cat_prices = np.clip(cat_prices, spec["min_price"], spec["price_mean"] * 3.5)
        cat_prices = np.round(cat_prices, 2)
        prices[mask] = cat_prices

        # Unit cost with slight per-item noise around category margin
        margin_noise = rng.normal(spec["margin"], 0.04, size=count)
        margin_noise = np.clip(margin_noise, 0.08, 0.55)
        unit_costs[mask] = np.round(cat_prices * (1.0 - margin_noise), 2)

        # Higher-priced items have slightly more critical reviews, lower conversion
        price_norm = (cat_prices - spec["price_mean"]) / max(spec["price_std"], 1.0)
        cat_ratings = spec["base_rating"] - 0.08 * price_norm + rng.normal(0, 0.48, size=count)
        ratings[mask] = np.round(np.clip(cat_ratings, 1.0, 5.0), 1)

        cat_conv = spec["base_conv"] * np.exp(-0.22 * np.clip(price_norm, -1.5, 2.5)) + rng.normal(0, 0.012, size=count)
        conv_rates[mask] = np.round(np.clip(cat_conv, 0.005, 0.22), 4)

        brands[mask] = rng.choice(spec["brands"], size=count)

    # Stock/inventory turnover proxy: units currently held in fulfillment centers
    stock_on_hand = rng.integers(25, 450, size=n_rows)
    discount_pct = np.round(rng.choice([0, 5, 10, 15, 20, 25, 30], size=n_rows, p=[0.42, 0.14, 0.16, 0.12, 0.08, 0.05, 0.03]), 1)
    regions = rng.choice(REGIONS, size=n_rows, p=REGION_WEIGHTS)
    customer_ids = [f"CUST-{cid:06d}" for cid in rng.integers(1000, 18500, size=n_rows)]
    product_ids = [f"ASIN-E{pid:05d}" for pid in rng.integers(100, 2600, size=n_rows)]
    order_ids = [f"AMZ-{oid:07d}" for oid in np.arange(1000000, 1000000 + n_rows)]

    df = pd.DataFrame({
        "order_id": order_ids,
        "order_timestamp": _format_mixed_timestamps(timestamps, rng),
        "customer_id": customer_ids,
        "customer_region": regions,
        "product_id": product_ids,
        "sub_category": chosen_cats,
        "brand": brands,
        "unit_price": prices,
        "unit_cost": unit_costs,
        "discount_pct": discount_pct,
        "order_quantity": quantities,
        "review_score": ratings,
        "conversion_rate": conv_rates,
        "stock_on_hand": stock_on_hand,
    })

    # --- Inject realistic data anomalies ---
    # 1. Missing values (~2% across key columns)
    for col, frac in [
        ("unit_price", 0.015),
        ("review_score", 0.030),
        ("sub_category", 0.008),
        ("customer_region", 0.012),
        ("conversion_rate", 0.018),
    ]:
        na_idx = rng.choice(n_rows, size=int(n_rows * frac), replace=False)
        df.loc[na_idx, col] = np.nan

    # 2. Inconsistent text casing & whitespace in sub_category & brand (~10%)
    messy_cat_idx = rng.choice(n_rows, size=int(n_rows * 0.10), replace=False)
    for idx in messy_cat_idx:
        val = df.at[idx, "sub_category"]
        if pd.notna(val):
            style = rng.integers(0, 3)
            if style == 0:
                df.at[idx, "sub_category"] = f"  {val.lower()} "
            elif style == 1:
                df.at[idx, "sub_category"] = val.upper()
            else:
                df.at[idx, "sub_category"] = f"{val}  "

    messy_brand_idx = rng.choice(n_rows, size=int(n_rows * 0.08), replace=False)
    for idx in messy_brand_idx:
        val = df.at[idx, "brand"]
        if pd.notna(val):
            df.at[idx, "brand"] = f" {val.lower()} "

    # 3. Pricing & order volume outliers (~0.8% each)
    price_outlier_idx = rng.choice(n_rows, size=int(n_rows * 0.008), replace=False)
    df.loc[price_outlier_idx, "unit_price"] = np.round(
        df.loc[price_outlier_idx, "unit_price"].fillna(300.0) * rng.uniform(12.0, 28.0, size=len(price_outlier_idx)),
        2,
    )

    qty_outlier_idx = rng.choice(n_rows, size=int(n_rows * 0.008), replace=False)
    df.loc[qty_outlier_idx, "order_quantity"] = rng.integers(35, 110, size=len(qty_outlier_idx)).astype(float)

    # 4. Duplicate records (~2.5%)
    n_dupes = int(n_rows * 0.025)
    dupe_rows = df.sample(n=n_dupes, random_state=seed)
    df = pd.concat([df, dupe_rows], ignore_index=True)
    df = df.sample(frac=1.0, random_state=seed).reset_index(drop=True)

    if output_path is not None:
        output_path.parent.mkdir(parents=True, exist_ok=True)
        df.to_csv(output_path, index=False)

    return df
