# Stock Market Anomaly Detection Capstone

## Project Objective
Build a leakage-safe, unsupervised anomaly detection system for stock market data. The system utilizes rolling statistics, rule-based detection, K-Means clustering, and DBSCAN to identify anomalies without using future data or external labels.

## Data Source
- **Location**: The project reads data from the local folder: `c:\Users\gunde\Downloads\archive`.
- **Dataset**: Based on the `jacksoncrow/stock-market-dataset`.
- **Universe**: QQQ (ETF) + 10 liquid stocks (AAPL, MSFT, AMZN, NVDA, META, GOOGL, TSLA, JPM, V, WMT).
- **Time Periods**:
  - **Train**: 2018 (Used for K-Means training & parameter tuning).
  - **Validation**: 2019 (Used for model refinement).
  - **Test**: 2020 Q1 (Jan-Mar) (Used for final evaluation).

## Features & Models
### Features (Past-Data Only)
1. **Daily Return**: Percentage change in Adjusted Close.
2. **Return Z-Score**: 63-day rolling window.
3. **Log-Volume Z-Score**: 21-day rolling window.
4. **Intraday Range Percentile**: (High - Low) / Close, ranked against last 63 days.

### Detectors
1. **Rule-Based**: Strict thresholds for crashes (`ret < 0, |z| > 2.5`), spikes, and volume shocks.
2. **K-Means**: Unsupervised clustering on 2018 training data; anomalies are points far from centroids.
3. **DBSCAN**: Density-based clustering with walk-forward analysis; isolates outliers in low-density regions.

### Market-Level Analysis
- Aggregates stats to calculate **Market Return** and **Market Breadth**.
- Flags market-wide anomalies if return is extreme or breadth is low (< 0.30).

## How to Run

1. **Prerequisites**:
   Ensure the dataset is present at `c:\Users\gunde\Downloads\archive`.

2. **Install Dependencies**:
   ```bash
   pip install -r requirements.txt
   ```

3. **Run the Pipeline**:
   ```bash
   python main.py
   ```
   This will load data, generate features, train models, and create the output files.

4. **Query Specific Date**:
   After running the pipeline, you can query a specific date report:
   ```bash
   python main.py --date 2020-03-16
   ```

## Output Formats

### 1. Daily Anomaly Card (`daily_anomaly_card.csv`)
Contains a log of all processed days/tickers with anomaly flags.

| Column | Description |
|--------|-------------|
| `date` | The trading date (YYYY-MM-DD). |
| `ticker` | Stock symbol. |
| `anomaly_flag` | `True` if **any** detector flagged this day. |
| `type` | Classification: `crash`, `spike`, `volume_shock`, `clustering_anomaly`, `density_anomaly`. |
| `ret` | Daily return. |
| `ret_z` | Return Z-score. |
| `volz` | Volume Z-score. |
| `range_pct` | Range percentile (0-100). |
| `why` | Detailed explanation (e.g., "Rule: crash; KMeans (Dist: 4.5)"). |

### 2. Market Day Table (`market_day_table.csv`)
Contains market-wide aggregated statistics.

| Column | Description |
|--------|-------------|
| `date` | The trading date. |
| `market_ret` | Average return of the universe for that day. |
| `breadth` | Fraction of stocks with positive returns (0.0 to 1.0). |
| `market_anomaly_flag` | `True` if the market is in minimal breadth or extreme return state. |

### 3. Monthly Report (`monthly_report.txt`)
A text summary grouping anomalies by month for easy reading.
