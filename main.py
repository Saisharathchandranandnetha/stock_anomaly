import argparse
import pandas as pd
import os
import sys

# Import modules
from data.loader import download_data, load_universe
from data.processor import split_data, get_universe_tickers
from features.builder import build_features
from detectors.rules import apply_rules
from detectors.kmeans import KMeansDetector
from detectors.dbscan import run_dbscan_walk_forward
from detectors.market import analyze_market_level
from serving.reporting import generate_daily_card, generate_market_card, generate_monthly_report
from serving.cli import run_date_query

def run_pipeline():
    print("Updates: Checking/Downloading Data...")
    data_path = download_data()
    universe = get_universe_tickers()
    
    # 1. Load Data
    stock_data = load_universe(data_path, universe)
    if not stock_data:
        print("Error: No data loaded.")
        return
    
    # 2. Build Features
    # Compute rolling statistics (returns, volatility, range) using past data only.
    processed_data = build_features(stock_data)
    
    # 3. Data Splitting
    # Train: 2018, Validation: 2019, Test: 2020-Q1
    train_dfs = []
    full_dfs = []
    
    for ticker, df in processed_data.items():
        df['ticker'] = ticker
        full_dfs.append(df)
        
        # Train set for K-Means (2018)
        mask_train = (df['Date'] >= '2018-01-01') & (df['Date'] <= '2018-12-31')
        train_dfs.append(df[mask_train])
        
    df_train_all = pd.concat(train_dfs, ignore_index=True)
    df_all_tickers = pd.concat(full_dfs, ignore_index=True)
    df_all_tickers = df_all_tickers.sort_values(['Date', 'ticker']).reset_index(drop=True)
    
    print(f"Total Data: {len(df_all_tickers)} rows. Train (2018): {len(df_train_all)} rows.")
    
    # 4. Anomaly Detection
    
    # A. Rule-Based Detector
    print("Running Rule-Based Detector...")
    df_scored = apply_rules(df_all_tickers)
    
    # B. K-Means Detector (Unsupervised)
    print("Training K-Means (2018 data)...")
    kmeans = KMeansDetector()
    kmeans.fit(df_train_all)
    
    print("Running K-Means Inference...")
    df_scored = kmeans.predict(df_scored)
    
    # C. DBSCAN Detector (Walk-Forward)
    print("Running DBSCAN (Walk-Forward)...")
    df_scored = run_dbscan_walk_forward(df_scored, train_end_date='2019-12-31')
    
    # 5. Market-Level Analysis
    print("Running Market-Level Analysis...")
    market_res = analyze_market_level(df_scored, train_end_date='2018-12-31')
    
    # 6. Generate Outputs
    print("Generating Outputs...")
    
    # Daily Anomaly Card & Market Table
    generate_daily_card(df_scored, 'daily_anomaly_card.csv')
    generate_market_card(market_res, 'market_day_table.csv')
    
    # Monthly Report
    generate_monthly_report(df_scored, market_res, 'monthly_report.txt')
    
    print("Pipeline Complete.")

def main():
    parser = argparse.ArgumentParser(description="Stock Anomaly Detection Capstone")
    parser.add_argument('--date', type=str, help='Query date in YYYY-MM-DD format')
    args = parser.parse_args()
    
    if args.date:
        run_date_query(args.date)
    else:
        run_pipeline()

if __name__ == "__main__":
    main()
