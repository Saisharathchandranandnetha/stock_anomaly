import pandas as pd
import numpy as np

def analyze_market_level(daily_results, train_end_date='2018-12-31'):
    """
    Aggregates ticker-level results to market-level.
    Computes Market Return and Breadth.
    Flags Market Anomalies.
    
    daily_results: DataFrame containing all tickers with 'Date' and 'ret'.
    """
    # daily_results is expected to be a concatenated DF of all tickers
    
    # 1. Aggregate per day
    market_df = daily_results.groupby('Date').agg({
        'ret': 'mean', # Market return = mean of stock returns
        # Breadth = fraction of stocks with positive return
        'ticker': 'count' # just to track N
    })
    
    # Calculate Breadth: group by date, count ret > 0
    # Custom agg is slower, let's do:
    pos_ret = daily_results[daily_results['ret'] > 0].groupby('Date')['ticker'].count()
    total = daily_results.groupby('Date')['ticker'].count()
    breadth = pos_ret / total
    # Fill NaN (days with 0 stocks? shouldn't happen) with 0
    breadth = breadth.fillna(0)
    
    market_df['market_ret'] = market_df['ret'] # rename
    market_df['breadth'] = breadth
    market_df = market_df.drop(columns=['ret', 'ticker'])
    
    # 2. Market Anomaly Logic
    # Threshold: Market Return > 95th percentile (calculated on Train data)
    # Breadth < 0.30
    
    # Filter Train set
    if isinstance(train_end_date, str):
        train_end_date = pd.Timestamp(train_end_date)
        
    train_slice = market_df[market_df.index <= train_end_date]
    if len(train_slice) == 0:
        # Fallback if no train data provided (e.g. running only test)
        thresh_95 = market_df['market_ret'].quantile(0.95)
    else:
        thresh_95 = train_slice['market_ret'].quantile(0.95)
        
    print(f"Market Return 95th Percentile (Train): {thresh_95:.4f}")
    
    market_df['market_anomaly_flag'] = (
        (market_df['market_ret'] > thresh_95) | 
        (market_df['breadth'] < 0.30)
    )
    
    return market_df.reset_index()
