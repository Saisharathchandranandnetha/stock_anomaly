import pandas as pd
import numpy as np

def compute_rolling_features(df):
    """
    Computes required features for anomaly detection.
    Strictly adheres to using past data only for statistics.
    """
    df = df.copy()
    
    # 1. Daily Return (Adj Close)
    # ret[t] = (Price[t] / Price[t-1]) - 1
    df['ret'] = df['Adj Close'].pct_change()
    
    # 2. Return Z-Score (63d rolling window of PAST data)
    past_ret = df['ret'].shift(1)
    rolling_ret_mean = past_ret.rolling(window=63).mean()
    rolling_ret_std = past_ret.rolling(window=63).std()
    
    # Avoid division by zero
    df['ret_z'] = (df['ret'] - rolling_ret_mean) / (rolling_ret_std + 1e-9)
    
    # 3. Log-Volume Z-Score (21d rolling of PAST data)
    df['log_vol'] = np.log(df['Volume'] + 1)
    past_log_vol = df['log_vol'].shift(1)
    rolling_vol_mean = past_log_vol.rolling(window=21).mean()
    rolling_vol_std = past_log_vol.rolling(window=21).std()
    
    df['volz'] = (df['log_vol'] - rolling_vol_mean) / (rolling_vol_std + 1e-9)
    
    # 4. Intraday Range Percentile (vs last 63 days)
    df['range_pct_val'] = (df['High'] - df['Low']) / df['Close']
    
    # Percentile rank against past 63 values
    # rolling apply or loop
    past_range = df['range_pct_val'].shift(1)
    
    def get_percentile(window, value):
        if len(window) < 1:
            return np.nan
        return (window < value).mean() * 100
    
    # Vectorized optimized computation for rolling rank
    ranges = df['range_pct_val'].values
    n = len(ranges)
    metrics = np.full(n, np.nan)
    
    window_size = 63
    
    for i in range(window_size + 1, n):
        # Window: i-window_size to i-1 (inclusive)
        # Value at i
        past_window = ranges[i-window_size : i]
        current_val = ranges[i]
        
        # Percentile: percent of past values strictly less than current
        # "Percentile vs last 63 days"
        count_less = np.sum(past_window < current_val)
        # We can define percentile as (count / total) * 100
        metrics[i] = (count_less / window_size) * 100
        
    df['range_pct'] = metrics
    
    # WARM-UP LOGIC
    # Drop rows where features are NaN due to windowing
    # Max window is 63. We shifted by 1, so indices 0..63 will be NaN.
    # We simply dropna on the feature columns.
    
    df = df.dropna(subset=['ret_z', 'volz', 'range_pct']).reset_index(drop=True)
    
    return df

def build_features(stock_data):
    """
    Applies feature engineering to a dict of DataFrames {ticker: df}.
    """
    processed_data = {}
    print("Building features (rolling windows: 63d, 21d)...")
    for ticker, df in stock_data.items():
        processed_data[ticker] = compute_rolling_features(df)
        print(f"Features built for {ticker}: {len(processed_data[ticker])} rows remaining after warm-up")
        
    return processed_data
