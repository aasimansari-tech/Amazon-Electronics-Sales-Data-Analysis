# Amazon Electronics Sales Data Analysis: Practical BI & EDA Pipeline

An end-to-end Python data science, exploratory analysis, and interactive business intelligence dashboard implementing the **Amazon Electronics Sales Data Analysis** specification:

1. **Data Ingestion, Cleansing & Preprocessing (`src/preprocessing.py`, `src/data_generator.py`)**
   - Generates or ingests large-scale Amazon Electronics e-commerce logs with realistic anomalies.
   - Deduplicates records, enforces unified `datetime64[ns]` timestamps across mixed formats, normalizes text categories/brands, and applies deterministic group-median/mode imputation.
   - Flags and removes pricing and order-volume outliers using Tukey's Interquartile Range ($\text{IQR} = Q_3 - Q_1$).

2. **Exploratory Data Analysis & Customer Profiling (`src/eda_insights.py`)**
   - Computes descriptive statistics (mean, median, variance, std, skewness).
   - Executes multi-index aggregations (`sub_category` × `pricing_tier`), hourly purchasing profiles, 3-month rolling time-series trends, and Pearson correlation matrices.
   - Calculates **product turnover velocity** and **capital efficiency** to generate actionable inventory, marketing, and pricing recommendations.

3. **Data Visualization & Trend Dissection (`src/visualizations.py`)**
   - Produces high-DPI Matplotlib & Seaborn charts (time-series line charts, distribution histograms & KDE plots, categorical bar plots, and correlation heatmaps) saved to `exports/figures/`.

4. **Interactive Web Application (`app.py`)**
   - Modern dark-themed Streamlit + Plotly dashboard with live IQR toggling, segment filtering, customer profiling, and CSV/JSON exports.

## Quick Start

```bash
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt

# 1. Run the end-to-end pipeline (generates data, figures & reports)
python -m src.run_pipeline

# 2. Run unit tests
pytest -v

# 3. Launch the interactive Streamlit dashboard
streamlit run app.py
```
