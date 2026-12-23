# Amazon Electronics Sales Data Analysis: Practical BI & EDA Pipeline

[![Python 3.10+](https://img.shields.io/badge/Python-3.10%2B-0D99FF?style=flat-square&logo=python&logoColor=white)](https://www.python.org/)
[![Streamlit](https://img.shields.io/badge/Dashboard-Streamlit-111111?style=flat-square&logo=streamlit&logoColor=white)](https://streamlit.io/)
[![Tests](https://img.shields.io/badge/Tests-Pytest%20Passing-16A34A?style=flat-square)](tests/test_pipeline.py)

An end-to-end Python data science, exploratory analysis, and interactive business intelligence dashboard implementing the **Amazon Electronics Sales Data Analysis** specification.

## Architecture

```mermaid
flowchart LR
    A["Raw E-Commerce Logs\n(Synthetic or Custom CSV)"] --> B["Preprocessing & Cleansing\nDedup · datetime64 · Imputation"]
    B --> C["IQR Statistical Integrity\nIQR = Q3 - Q1 Tukey Fences"]
    C --> D["EDA & Customer Profiling\nRFM · Hourly · Multi-Index"]
    D --> E["Visualizations & BI UI\nMatplotlib · Seaborn · Streamlit"]
    D --> F["Strategic Insights\nTurnover · What-If Simulator"]
```

## Core Subsystems

1. **Data Ingestion, Cleansing & Preprocessing (`src/preprocessing.py`, `src/data_generator.py`)**
   - Generates large-scale Amazon Electronics e-commerce logs or ingests any custom CSV via an interactive **Column Mapper**.
   - Deduplicates records, enforces unified `datetime64[ns]` timestamps across mixed formats, normalizes text categories/brands, and applies deterministic group-median/mode imputation.
   - Flags and removes pricing and order-volume outliers using Tukey's Interquartile Range ($\text{IQR} = Q_3 - Q_1$).

2. **Exploratory Data Analysis & Customer Profiling (`src/eda_insights.py`)**
   - Computes descriptive statistics (mean, median, variance, std, skewness).
   - Executes multi-index aggregations (`sub_category` × `pricing_tier`), hourly purchasing profiles, **Customer RFM & Repeat-Buyer segmentation**, 3-month rolling time-series trends, and Pearson correlation matrices.
   - Calculates **product turnover velocity** and **capital efficiency**, paired with an **Interactive What-If Pricing & Discount Simulator**.

3. **Data Visualization & Trend Dissection (`src/visualizations.py`)**
   - Produces high-DPI Matplotlib & Seaborn charts (time-series line charts, distribution histograms & KDE plots, categorical bar plots, and correlation heatmaps) saved to `exports/figures/`.

4. **Interactive Web Application (`app.py`)**
   - Gallery-white editorial Streamlit + Plotly dashboard with tabular numerals, dual-capsule status pills, live IQR toggling, custom CSV column mapping, and CSV/JSON exports.

## Quick Start

```bash
git clone https://github.com/aasimansari-tech/Amazon-Electronics-Sales-Data-Analysis.git
cd Amazon-Electronics-Sales-Data-Analysis

python -m venv .venv
# Windows: .venv\Scripts\activate | macOS/Linux: source .venv/bin/activate
pip install -r requirements.txt

# 1. Run the end-to-end pipeline (generates data, figures & reports)
python -m src.run_pipeline

# 2. Run unit tests
pytest -v

# 3. Launch the interactive Streamlit dashboard
streamlit run app.py
```

## Deploy to Streamlit Community Cloud

1. Push this repository to GitHub (already structured with `app.py`, `requirements.txt`, and `.streamlit/config.toml` at the root).
2. Visit [share.streamlit.io](https://share.streamlit.io/), select this repository, set **Main file path** to `app.py`, and click **Deploy**.
