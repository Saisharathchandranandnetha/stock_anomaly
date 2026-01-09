import pandas as pd
import os
import sys

def run_date_query(date_str):
    """
    Executes the Date Query (Requirement C).
    Input: YYYY-MM-DD
    Output: Market status, List of anomalous tickers with reasons.
    """
    
    # Check if CSVs exist
    card_path = 'daily_anomaly_card.csv'
    market_path = 'market_day_table.csv'
    
    if not os.path.exists(card_path) or not os.path.exists(market_path):
        print("Error: Output CSVs not found. Please run the pipeline first (python main.py).")
        return

    try:
        # Load Data
        
        # 1. Market Status
        market_df = pd.read_csv(market_path)
        market_row = market_df[market_df['date'] == date_str]
        
        print(f"\n--- REPORT FOR {date_str} ---")
        
        if market_row.empty:
            print("Market Status: Data not found for this date.")
        else:
            status = "ANOMALY" if market_row.iloc[0]['market_anomaly_flag'] else "NORMAL"
            ret = market_row.iloc[0]['market_ret']
            breadth = market_row.iloc[0]['breadth']
            print(f"Market Status: {status}")
            print(f"Market Return: {ret:.4f}")
            print(f"Market Breadth: {breadth:.4f}")
            
        print("-" * 30)
        
        # 2. Anomalous Tickers
        card_df = pd.read_csv(card_path)
        day_anomalies = card_df[
            (card_df['date'] == date_str) & 
            (card_df['anomaly_flag'] == True)
        ]
        
        if day_anomalies.empty:
            print("No ticker anomalies detected.")
        else:
            print("Anomalous Tickers:")
            # date, ticker, anomaly_flag, type, ret, ret_z, volz, range_pct, why
            # Print tabular cleanly
            print(f"{'Ticker':<10} {'Type':<20} {'Why'}")
            for _, row in day_anomalies.iterrows():
                print(f"{row['ticker']:<10} {row['type']:<20} {row['why']}")
                
        print("----------------------------\n")
        
    except Exception as e:
        print(f"Error querying date: {e}")
