# import kagglehub # Removed Kaggle dependency
import os
import glob
import pandas as pd

def download_data():
    """Returns the local dataset path."""
    # Local path as specified
    path = r"c:\Users\gunde\Downloads\archive"
    print(f"Using local dataset at: {path}")
    return path

def load_universe(data_path, tickers):
    """
    Loads data for the specified tickers from the downloaded path.
    Returns a dictionary of {ticker: dataframe}.
    """
    stock_data = {}
    
    # The dataset structure usually has a 'stocks' folder.
    print(f"Loading data for universe: {tickers}")
    
    for ticker in tickers:
        # Search for ticker.csv
        search_pattern = os.path.join(data_path, "**", f"{ticker}.csv")
        files = glob.glob(search_pattern, recursive=True)
        
        if not files:
            print(f"Warning: Data for {ticker} not found.")
            continue
            
        file_path = files[0] # Take the first match
        try:
            df = pd.read_csv(file_path)
            # Ensure Date is datetime
            df['Date'] = pd.to_datetime(df['Date'])
            df = df.sort_values('Date').reset_index(drop=True)
            stock_data[ticker] = df
            print(f"Loaded {ticker}: {len(df)} rows")
        except Exception as e:
            print(f"Error loading {ticker}: {e}")
            
    return stock_data
