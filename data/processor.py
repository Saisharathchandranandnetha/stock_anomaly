import pandas as pd
import os

UNIVERSE = [
    'QQQ', 'AAPL', 'MSFT', 'AMZN', 'NVDA', 'META', 
    'GOOGL', 'TSLA', 'JPM', 'V', 'WMT'
]

def split_data(stock_data):
    """
    Splits data into Train (2018), Validation (2019), and Test (2020-01-01 to 2020-03-31).
    Returns a dictionary structure:
    {
        'train': {ticker: df},
        'val': {ticker: df},
        'test': {ticker: df}
    }
    """
    split_data = {'train': {}, 'val': {}, 'test': {}}
    
    print("Splitting data into Train (2018), Val (2019), Test (2020 Q1)...")
    
    for ticker, df in stock_data.items():
        df = df.sort_values('Date').reset_index(drop=True)
        
        # Train: 2018 | Val: 2019 | Test: 2020 Q1
        mask_train = (df['Date'] >= '2018-01-01') & (df['Date'] <= '2018-12-31')
        mask_val = (df['Date'] >= '2019-01-01') & (df['Date'] <= '2019-12-31')
        mask_test = (df['Date'] >= '2020-01-01') & (df['Date'] <= '2020-03-31')
        
        split_data['train'][ticker] = df[mask_train].copy()
        split_data['val'][ticker] = df[mask_val].copy()
        split_data['test'][ticker] = df[mask_test].copy()
        
        print(f"{ticker}: Train={sum(mask_train)}, Val={sum(mask_val)}, Test={sum(mask_test)}")
        
    return split_data

def get_universe_tickers():
    return UNIVERSE
